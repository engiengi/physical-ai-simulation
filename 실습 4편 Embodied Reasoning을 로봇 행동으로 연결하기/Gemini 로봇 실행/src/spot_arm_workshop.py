"""Part 4 entry point for the shared Spot+Arm workshop."""
import runpy
import sys
from pathlib import Path

root = next(p for p in Path(__file__).resolve().parents if (p / "실습 6편 내 작업환경에 맞는 로봇과 시스템 설계").is_dir())
shared = root / "실습 6편 내 작업환경에 맞는 로봇과 시스템 설계/experimental/spot_arm_cleanup"
if "--explain" in sys.argv:
    import argparse, json
    sys.path.insert(0, str(shared))
    from workshop_commands import parse_instruction
    parser = argparse.ArgumentParser()
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    print(json.dumps(parse_instruction(args.text), ensure_ascii=False, indent=2))
    raise SystemExit(0)
if "--send" in sys.argv:
    sys.argv.remove("--send")
    target = shared / "student_commands.py"
else:
    sys.argv.append("--workshop")
    target = shared / "run_factory.py"
sys.path.insert(0, str(shared))
runpy.run_path(str(target), run_name="__main__")
