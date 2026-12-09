"""Read-only inventory of checkpoint files; does not certify recovery integrity."""
import argparse
import json
from pathlib import Path


def inspect(root):
    for checkpoint in sorted(root.glob('checkpoint-*')):
        print(f'\n{checkpoint}', flush=True)
        if not checkpoint.is_dir():
            continue
        sizes = {p.name: p.stat().st_size for p in checkpoint.iterdir() if p.is_file()}
        print(json.dumps(sizes, indent=2), flush=True)
        required = ['config.json', 'model.safetensors', 'trainer_state.json',
                    'optimizer.pt', 'scheduler.pt', 'rng_state.pth']
        missing = [name for name in required if not sizes.get(name, 0)]
        print('Missing or empty files:', missing, flush=True)
        state = checkpoint / 'trainer_state.json'
        if state.is_file():
            try:
                data = json.loads(state.read_text())
                print('Global step:', data.get('global_step'))
                print('Best model checkpoint:', data.get('best_model_checkpoint'))
            except (ValueError, OSError) as exc:
                print('Cannot read trainer state:', str(exc))
    print('\nFile presence alone does not establish checkpoint integrity.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint_root', type=Path)
    inspect(parser.parse_args().checkpoint_root)
