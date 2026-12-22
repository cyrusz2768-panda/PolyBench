"""Command-line entry points for local runs and redacted JSONL export."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import report, runner, storage
from .dataset import LANGUAGES
from .experiments import MODES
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
    run.add_argument("--language", choices=LANGUAGES, help="筛选基础或对照题干的语言")
    run.add_argument("--mode", choices=MODES, default="base", help="实验模式，默认 base")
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
    results = commands.add_parser("report", parents=[common], help="离线判分，按运行分别统计")
    results.add_argument("others", nargs="*", help="其他运行编号")
    results.add_argument("--json", action="store_true", help="输出含逐条判定和错误索引的 JSON 数组")
    review = commands.add_parser("review", parents=[common], help="追加切换实验人工复核依据")
    review.add_argument("request_id", type=int)
    review.add_argument("--language", required=True, choices=report.REVIEW_LANGUAGES, help="实际回答语言")
    review.add_argument("--format", required=True, choices=("pass", "fail"), help="完整句及方向与百分比要求")
    review.add_argument("--percent", help="复核后的百分数，例如 -4，省略则沿用自动解析值")
    review.add_argument("--reason", required=True, help="不含敏感信息的复核依据")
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
                        mode=args.mode, rounds=args.rounds, stop_after=args.stop_after)


def _redacted(value):
    if isinstance(value, dict):
        return {k: _redacted(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redacted(v) for v in value]
    return redact(value) if isinstance(value, str) else value


def main(argv=None):
    args = parser().parse_args(argv)
    write = args.command in ("run", "resume", "review")
    try:
        if args.command in ("run", "resume") and args.stop_after is not None and args.stop_after < 1:
            raise ValueError("--stop-after 需要正整数")
        with storage.database(args.db, write=write) as db:
            if args.command == "review":
                report.review(db, args.run_id, args.request_id, args.language, args.format == "pass",
                              args.percent, args.reason)
                print(f"已追加请求 {args.request_id} 的复核记录")
                return 0
            if args.command == "report":
                reports = [report.build(db, name) for name in [args.run_id, *args.others]]
                if args.json:
                    print(json.dumps(_redacted(reports), ensure_ascii=False))
                else:
                    for result in reports:
                        for line in report.render(result):
                            print(redact(line))
                return 0
            if args.command == "run":
                stats = _start(db, args)
            elif args.command == "resume":
                stats = runner.resume(db, args.run_id, stop_after=args.stop_after)
            else:
                stats = storage.progress(db, args.run_id)
            if args.command == "export":
                for row in storage.results(db, args.run_id, attempts=args.attempts):
                    print(json.dumps(_redacted(dict(row)), ensure_ascii=False))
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
