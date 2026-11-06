"""Rebuild bài 3.3 bằng StateGraph, duyệt trước khi ghi file."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("react_33", HERE.parent / "3.3_ReAct/react_agent.py")
react = importlib.util.module_from_spec(spec)
spec.loader.exec_module(react)
PROMPT = react.SYSTEM_PROMPT + """
Bạn có thêm tool write_file: action_input là JSON object {"path":"note.txt","content":"nội dung"}.
Chỉ ghi file khi người dùng yêu cầu. File nằm trong thư mục outputs.
Tool này cần người dùng duyệt; bị từ chối thì tôn trọng quyết định, không thử ghi lại.
Với write_file, action_input là object thay vì chuỗi. Các tool cũ giữ nguyên giao thức.
"""
SAFE_TOOLS = {"search_web": react.search_web, "calculate": react.calculate,
              "get_current_time": react.get_current_time}
DANGEROUS = {"write_file"}


class AgentState(TypedDict):
    messages: list[dict]
    pending: dict
    approved: bool
    tool_calls: int
    steps: int
    status: str
    answer: str
    trace: list[dict]


def initial_state(question):
    return {"messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": question}],
            "pending": {}, "approved": False, "tool_calls": 0, "steps": 0,
            "status": "running", "answer": "", "trace": []}


def observation(state, value, **extra):
    event = {**state["pending"], "observation": value, **extra}
    return {"messages": state["messages"] + [{"role": "user", "content":
            "Observation: " + json.dumps(value, ensure_ascii=False)}],
            "trace": state["trace"] + [event], "pending": {}, "approved": False}


def build_graph(llm=react.call_llm, output_dir=HERE / "outputs", max_tool_calls=5):
    if max_tool_calls < 1:
        raise ValueError("max_tool_calls phải >= 1")
    output_dir = Path(output_dir).resolve()

    def agent(state):
        if state["steps"] >= max_tool_calls + 6:
            return {"status": "max_steps", "answer": "Đã hết số bước."}
        raw = llm(state["messages"])
        update = {"messages": state["messages"] + [{"role": "assistant", "content": raw}],
                  "steps": state["steps"] + 1, "pending": {}, "approved": False}
        try:
            decision = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip()))
            if not isinstance(decision, dict):
                raise ValueError("Phản hồi phải là JSON object")
            if "final_answer" in decision:
                if not isinstance(decision["final_answer"], str) or not decision["final_answer"].strip():
                    raise ValueError("final_answer phải là chuỗi không rỗng")
                return {**update, "status": "completed", "answer": decision["final_answer"]}
            action, arg = decision["action"], decision["action_input"]
            if action not in SAFE_TOOLS and action not in DANGEROUS:
                raise ValueError("Tool không tồn tại")
            if state["tool_calls"] >= max_tool_calls:
                return {**update, "status": "max_tool_calls", "answer": "Đã hết ngân sách tool."}
            if action == "write_file":
                if not isinstance(arg, dict) or set(arg) != {"path", "content"}:
                    raise ValueError("write_file cần path và content")
                if not all(isinstance(v, str) for v in arg.values()) or not arg["path"]:
                    raise ValueError("path và content phải là chuỗi, path không rỗng")
                target = (output_dir / arg["path"]).resolve()
                if not target.is_relative_to(output_dir) or target == output_dir:
                    raise ValueError("Chỉ được ghi trong outputs")
            elif not isinstance(arg, str) or (action == "get_current_time" and arg):
                raise ValueError("Input tool không hợp lệ")
            return {**update, "pending": {"action": action, "action_input": arg}}
        except (ValueError, TypeError, KeyError) as error:
            return {**update, "messages": update["messages"] + [{"role": "user", "content":
                    "Observation: " + json.dumps({"error": str(error)}, ensure_ascii=False)}]}

    def route(state):
        if state["status"] != "running":
            return END
        if not state["pending"]:
            return "agent"
        return "approval" if state["pending"]["action"] in DANGEROUS else "execute"

    def approval(state):
        # Không side effect, không try/except quanh interrupt: node chạy lại khi resume.
        answer = interrupt({"question": "Cho phép action này?", **state["pending"]})
        return {"approved": answer is True}

    def rejected(state):
        return {**observation(state, {"denied": True, "message": "Người dùng từ chối; chưa ghi file."}),
                "tool_calls": state["tool_calls"] + 1}

    def execute(state):
        action, arg = state["pending"]["action"], state["pending"]["action_input"]
        try:
            if action in DANGEROUS:
                if state["approved"] is not True:
                    raise ValueError("Chưa được duyệt")
                target = (output_dir / arg["path"]).resolve()
                if not target.is_relative_to(output_dir) or target == output_dir:
                    raise ValueError("Đường dẫn nằm ngoài outputs")
                target.parent.mkdir(parents=True, exist_ok=True)
                # Không ghi đè file đã có; tránh lặp side effect khi chạy lại.
                with target.open("x", encoding="utf-8") as file:
                    file.write(arg["content"])
                value = {"written": str(target), "characters": len(arg["content"])}
            else:
                value = SAFE_TOOLS[action]() if action == "get_current_time" else SAFE_TOOLS[action](arg)
        except Exception as error:
            value = {"error": str(error)}
        return {**observation(state, value), "tool_calls": state["tool_calls"] + 1}

    graph = StateGraph(AgentState)
    for name, node in [("agent", agent), ("approval", approval), ("execute", execute), ("rejected", rejected)]:
        graph.add_node(name, node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, [END, "agent", "approval", "execute"])
    graph.add_conditional_edges("approval", lambda s: "execute" if s["approved"] else "rejected",
                                ["execute", "rejected"])
    graph.add_edge("execute", "agent")
    graph.add_edge("rejected", "agent")
    return graph.compile(checkpointer=InMemorySaver())


def demo_llm(messages):
    """Kịch bản offline; orchestration và write_file vẫn chạy thật."""
    observations = [m for m in messages if m["content"].startswith("Observation:")]
    if not observations:
        return json.dumps({"action": "calculate", "action_input": "3*7"})
    if len(observations) == 1:
        return json.dumps({"action": "write_file", "action_input": {
            "path": f"demo-{uuid4().hex[:8]}.txt", "content": "3 * 7 = 21\n"}})
    return json.dumps({"final_answer": "Kết quả là 21. Observation ghi nhận quyết định lưu file."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["ask", "demo"])
    parser.add_argument("question", nargs="?", default="Tính 3*7 rồi lưu kết quả vào file.")
    args = parser.parse_args()
    graph = build_graph(demo_llm if args.mode == "demo" else react.call_llm)
    config = {"configurable": {"thread_id": uuid4().hex}, "recursion_limit": 100}
    result = graph.invoke(initial_state(args.question), config)
    while result.get("__interrupt__"):
        print("\nPAUSED — file chưa được ghi:")
        print(json.dumps(result["__interrupt__"][0].value, ensure_ascii=False, indent=2))
        try:
            approved = input("Cho phép? [y/N]: ").strip().lower() == "y"
        except EOFError:
            approved = False
        result = graph.invoke(Command(resume=approved), config)
    print(json.dumps({k: result[k] for k in ("status", "answer", "tool_calls", "trace")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
