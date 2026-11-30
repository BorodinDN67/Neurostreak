from pathlib import Path
import shutil
import numpy as np

SOURCE = Path(r'E:\data')
TARGET = Path(r'E:\ train')
# distance: (first row, exclusive last row, number of frames)
TRAIN = {'10m': (1260, 2048, 400), '13m': (1240, 2048, 349),
         '15m': (1230, 2048, 300), '20m': (1190, 2048, 267)}


def main():
    jobs = []
    total = 0
    for distance, (start, end, count) in TRAIN.items():
        folder = f'clean_water_{distance}_cwt_offline'
        for frame in range(1, count + 1):
            src = SOURCE / folder / f'{frame:03d}.npy'
            dst = TARGET / folder / src.name
            arr = np.load(src, mmap_mode='r', allow_pickle=False)
            if arr.ndim != 3 or arr.shape[1] != 2048:
                raise ValueError(f'Unexpected shape: {src}: {arr.shape}')
            if dst.exists():
                raise FileExistsError(dst)
            total += arr[:, start:end, :].nbytes + 4096
            jobs.append((src, dst, start, end))
    TARGET.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(TARGET).free < total:
        raise OSError(f'Not enough space: need approximately {total / 1e9:.2f} GB')
    for i, (src, dst, start, end) in enumerate(jobs, 1):
        dst.parent.mkdir(parents=True, exist_ok=True)
        arr = np.load(src, mmap_mode='r', allow_pickle=False)
        tmp = dst.with_suffix('.tmp')
        with tmp.open('xb') as f:
            np.save(f, arr[:, start:end, :], allow_pickle=False)
        tmp.rename(dst)
        print(f'[{i}/{len(jobs)}] {dst}', flush=True)
    print('Done.')


if __name__ == '__main__':
    main()
