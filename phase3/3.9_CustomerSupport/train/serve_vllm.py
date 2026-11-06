"""Chạy vLLM OpenAI server như `vllm serve`, nhưng bật xgrammar:disable-any-whitespace cho JSON có schema.

vLLM 0.8.5 hỗ trợ tùy chọn này trong backend nhưng argparse của CLI chặn chuỗi có dấu ':'. Không bật thì với
JSON schema, model nhỏ đôi khi sinh khoảng trắng liên tục đến hết max_tokens → JSON cụt.
"""
import uvloop
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.utils import FlexibleArgumentParser

if __name__ == '__main__':
    args = make_arg_parser(FlexibleArgumentParser()).parse_args()
    args.guided_decoding_backend = 'xgrammar:disable-any-whitespace'
    validate_parsed_serve_args(args)
    uvloop.run(run_server(args))
