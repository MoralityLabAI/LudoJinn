"""Validate every bounded PR-01 SweepWeave export with a GPTStoryworld checkout."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pr01_sweepweave', HERE / 'sweepweave.py')
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gptstoryworld', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    checkout = args.gptstoryworld.resolve()
    scripts = checkout / 'codex-skills' / 'storyworld-building' / 'scripts'
    validator = scripts / 'sweepweave_validator.py'
    converter = scripts / 'json_to_swmd.py'
    validate = runpy.run_path(str(validator))['validate_storyworld']
    render = runpy.run_path(str(converter))['emit_minified']
    revision = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    summary = []
    with tempfile.TemporaryDirectory(prefix='pr01-sweepweave-') as folder:
        output = Path(folder) / 'world.json'
        for record in sw.records():
            modes = ('base', 'counterfactual') if 'simulation' in record or 'counterfactual' in record else ('base',)
            for mode in modes:
                world, audit = sw.compile_world(record, mode)
                output.write_text(json.dumps(world, ensure_ascii=False), encoding='utf-8')
                errors = validate(str(output))
                if errors:
                    raise ValueError(f'{record["case_id"]}/{mode}: {errors}')
                markdown = render(world)
                if not markdown.strip():
                    raise ValueError('empty SWMD conversion')
                summary.append({'case_id': record['case_id'], 'mode': mode, 'encounters': len(world['encounters']),
                                'terminal_paths': sum(item['ending'] is not None for item in audit.values())})
    receipt = {'gptstoryworld_commit': revision,
               'tool_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (validator, converter)},
               'exports': len(summary), 'terminal_paths': sum(row['terminal_paths'] for row in summary),
               'results': summary}
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f"Validated and converted {receipt['exports']} worlds and {receipt['terminal_paths']} terminal paths")


if __name__ == '__main__':
    main()
