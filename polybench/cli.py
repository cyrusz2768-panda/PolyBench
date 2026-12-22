"""Command-line entry points for local runs and redacted JSONL export."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import runner, storage
from .dataset import LANGUAGES
from .providers import redact


class Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error(redact(message))


def parser():
    cli = Parser(prog="python3 -m polybench", description="无参数时执行离线基线校验")
    commands = cli.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("run_id", help="运行编号，用英文字母或数字开头，可含 . _ -")
    common.add_argument("--db", type=Path, default=Path(".polybench/runs.sqlite3"))
    run = commands.add_parser("run", parents=[common], help="新建运行，默认离线模拟")
    resume = commands.add_parser("resume", parents=[common], help="按原计划续跑")
    for command in (run, resume):
        command.add_argument("--stop-after", type=int, help="本次进程执行 N 次尝试后暂停")
    run.add_argument("--provider", choices=("mock", "ollama", "openai"), default="mock")
    run.add_argument("--model", help="真实服务必须指定模型版本")
    run.add_argument("--question", help="仅运行指定题号")
    run.add_argument("--language", choices=LANGUAGES, help="仅运行指定语言")
    run.add_argument("--rounds", type=int, default=1)
    run.add_argument("--temperature", type=float, default=0)
    run.add_argument("--max-tokens", type=int, default=128)
    run.add_argument("--timeout", type=float, default=30, help="网络超时秒数")
    run.add_argument("--max-retries", type=int, default=2)
    run.add_argument("--max-input-chars", type=int, default=4096)
    run.add_argument("--max-calls", type=int, help="整批尝试上限，默认模拟 200，真实 4")
    run.add_argument("--rpm", type=int, help="每分钟请求上限，默认模拟不限，真实 60")
    commands.add_parser("status", parents=[common], help="查看进度和错误统计")
    export = commands.add_parser("export", parents=[common], help="输出最终结果 JSONL")
    export.add_argument("--attempts", action="store_true", help="改为导出所有尝试")
    return cli


def _start(db, args):
    mock = args.provider == "mock"
    if not mock and not args.model:
        raise ValueError("真实服务需要 --model 指定模型版本")
    config = runner.Config(
        provider=args.provider, model=args.model or "mock-v1",
        temperature=args.temperature, max_tokens=args.max_tokens, timeout=args.timeout,
        max_retries=args.max_retries, max_input_chars=args.max_input_chars,
        max_calls=args.max_calls if args.max_calls is not None else (200 if mock else 4),
        rpm=args.rpm if args.rpm is not None else (0 if mock else 60),
    )
    return runner.start(db, args.run_id, config, question=args.question, language=args.language,
                        rounds=args.rounds, stop_after=args.stop_after)


def main(argv=None):
    args = parser().parse_args(argv)
    write = args.command in ("run", "resume")
    try:
        if write and args.stop_after is not None and args.stop_after < 1:
            raise ValueError("--stop-after 需要正整数")
        with storage.database(args.db, write=write) as db:
            if args.command == "run":
                stats = _start(db, args)
            elif args.command == "resume":
                stats = runner.resume(db, args.run_id, stop_after=args.stop_after)
            else:
                stats = storage.progress(db, args.run_id)
            if args.command == "export":
                for row in storage.results(db, args.run_id, attempts=args.attempts):
                    data = {k: redact(v) if isinstance(v, str) else v for k, v in dict(row).items()}
                    print(json.dumps(data, ensure_ascii=False))
                return 0
            counts = storage.status_counts(db, args.run_id)
            print(f"{redact(args.run_id)} · 已结束 {stats['finished']}/{stats['planned']} · "
                  f"最终失败 {stats['failed']} · 尝试 {stats['attempts']} · "
                  + " ".join(f"{status}={count}" for status, count in counts))
            return int(write and stats["failed"] > 0)
    except KeyboardInterrupt:
        print("运行中断，可用 status 查看已保存进度。", file=sys.stderr)
        return 130
    except ValueError as exc:
        print(redact(str(exc)), file=sys.stderr)
    except (sqlite3.Error, OSError):
        print("读写失败，请检查题库、数据库路径及文件权限。", file=sys.stderr)
    return 2
