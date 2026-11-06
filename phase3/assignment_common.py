"""Import lại các bài có tên folder chứa dấu chấm, không copy code cũ."""
import importlib.util
from pathlib import Path
import sys

PHASE3 = Path(__file__).resolve().parent


def load_assignment(name, relative_path):
    if name in sys.modules:
        return sys.modules[name]
    path = PHASE3 / relative_path
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_react():
    return load_assignment('assignment_react', '3.3_ReAct/react_agent.py')


def load_rag():
    return load_assignment('assignment_rag', '3.2_RAG/rag_from_scratch.py')
