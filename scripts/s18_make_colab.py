"""
[18-colab] 구글 코랩에서 GVHMR을 돌리는 노트북 만들기 (실험 H)

GVHMR은 GPU가 필요해서 코랩(T4)에서 돌린다. 노트북은 colab/gvhmr_batch.py 코드를 그대로 넣어 쓰므로
비공개 저장소를 코랩에서 clone할 필요가 없다 (k1_make_colab.py 와 같은 방식).

노트북이 하는 일
  1. 구글 드라이브 연결, MoCap 폴더에서 SMPL·SMPL-X 파일을 이름으로 찾아 GVHMR이 읽는 자리와 이름으로 복사
  2. GVHMR 설치: 코랩 기본 파이썬과 따로 파이썬 3.10 환경을 만든다
     (GVHMR의 requirements.txt가 torch 2.3.0 + 파이썬 3.10용 pytorch3d 휠로 고정돼 있어서 코랩 기본 파이썬에는 안 깔릴 수 있음)
  3. 가중치 4개(gvhmr, hmr2, vitpose, yolo) 받기: 공식 코랩 노트북이 쓰는 Hugging Face 저장소에서 받고 sha256 확인, 안 되면 공식 구글 드라이브
  4. MoCap/videos 아래 영상을 전부 처리 → MoCap/gvhmr_out (이미 있는 건 건너뜀)
  5. (선택) AIST++ 30시퀀스의 c01 영상을 코랩에서 직접 받아 처리 → MoCap/gvhmr_out/aist

사용: python s18_make_colab.py  → ../colab/gvhmr_extract.ipynb
코랩: 파일 → 노트북 업로드 → 런타임 유형 T4 GPU → 위에서부터 차례로 실행
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GVHMR_COMMIT = "ee960bb6e2ea2d381aa97f08e9b71ef320b624b1"          # 2026-11-30에 설치를 확인한 버전
HF_REV = "21b32d5389e2e59c0737d4c4095bbc0b8c23f66b"                # huggingface.co/camenduru/GVHMR (공식 코랩 노트북이 쓰는 곳)
CKPTS = [  # (GVHMR 안의 경로, 크기, sha256)
    ("gvhmr/gvhmr_siga24_release.ckpt", 163508011, "4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91"),
    ("hmr2/epoch=10-step=25000.ckpt", 2709494041, "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e"),
    ("vitpose/vitpose-h-multi-coco.pth", 2549075546, "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc"),
    ("yolo/yolov8x.pt", 136867539, "c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b"),
]
OFFICIAL_DRIVE = "https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD"


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


INTRO = """# GVHMR로 영상에서 3D 관절 뽑기 (코랩, 실험 H)

실행 전에 구글 드라이브에 준비할 것 (`내 드라이브/MoCap/` 아래)

| 무엇 | 어디에 | 비고 |
|---|---|---|
| SMPL, SMPL-X 모델 파일 | `MoCap/` 아래 아무 곳 | 이름으로 찾는다: `basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl`, `SMPLX_NEUTRAL.npz` (남·여 파일은 있으면 같이 복사) |
| 내 발차기 영상 | `MoCap/videos/train/<클래스>/*.mp4`, `MoCap/videos/test/<클래스>/*.mp4`, `MoCap/videos/test2/<클래스>/*.mp4` | 맥북의 `data/raw_videos`, `data/test_videos`, `data/test2_videos` 를 폴더째 올리고 이름만 train, test, test2로. 클래스 폴더는 `front_kick`, `roundhouse_kick`, `tornado_kick` |

- 영상은 `s0`가 이미 잘라 둔 파일(`<id>_<시작>-<끝>.mp4`)을 그대로 올린다. 파일 이름이 MediaPipe npz와 같아야 나중에 짝이 맞는다.
- AIST++ 영상 30개는 올릴 필요 없다. 아래에서 코랩이 직접 받는다 (`RUN_AIST = False` 로 끌 수 있음).
- 결과는 `MoCap/gvhmr_out/` 에 영상마다 npz 하나씩 생긴다. 중간에 끊겨도 다시 실행하면 이어서 한다.

순서: 런타임 → 런타임 유형 변경 → T4 GPU → 위에서부터 셀을 차례로 실행. 설치 약 10분, 가중치 받기 약 5분."""

MOUNT = """from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
MOCAP = Path('/content/drive/MyDrive/MoCap')
VIDEOS = MOCAP / 'videos'          # 내 영상: videos/<split>/<class>/*.mp4
OUT = MOCAP / 'gvhmr_out'          # 결과
RUN_AIST = True                    # AIST++ 30시퀀스도 처리할지 (정답 비교용)
PY = '/content/gvhmr_env/bin/python'
GVHMR = Path('/content/GVHMR')

# SMPL·SMPL-X 파일을 이름으로 찾는다 (폴더가 어떻게 돼 있든 MoCap 아래 전체에서)
BODY_MODELS = {
    'smpl/SMPL_NEUTRAL.pkl': 'basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl',
    'smpl/SMPL_MALE.pkl': 'basicmodel_m_lbs_10_207_0_v1.1.0.pkl',
    'smpl/SMPL_FEMALE.pkl': 'basicmodel_f_lbs_10_207_0_v1.1.0.pkl',
    'smplx/SMPLX_NEUTRAL.npz': 'SMPLX_NEUTRAL.npz',
    'smplx/SMPLX_MALE.npz': 'SMPLX_MALE.npz',
    'smplx/SMPLX_FEMALE.npz': 'SMPLX_FEMALE.npz',
}
found = {}
for dst, name in BODY_MODELS.items():
    hits = sorted(p for p in MOCAP.rglob(name) if 'gvhmr_out' not in p.parts)
    if hits:
        found[dst] = hits[0]
    print(f"{'찾음' if hits else '없음'}  {name}" + (f"  ← {hits[0].relative_to(MOCAP)}" if hits else ''))
assert 'smplx/SMPLX_NEUTRAL.npz' in found, 'SMPLX_NEUTRAL.npz 가 MoCap 아래에 없음 (GVHMR이 꼭 필요로 하는 파일)'
assert 'smpl/SMPL_NEUTRAL.pkl' in found, 'basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl 이 MoCap 아래에 없음'

exts = ('.mp4', '.mov', '.m4v', '.avi')
vids = sorted(p for p in VIDEOS.rglob('*') if p.suffix.lower() in exts) if VIDEOS.exists() else []
print(f"\\n영상 {len(vids)}개")
for d in sorted({p.parent for p in vids}):
    print(f"  {d.relative_to(VIDEOS)}: {sum(p.parent == d for p in vids)}개")
if not vids:
    print('  아직 없음 → MoCap/videos/<split>/<class>/ 에 올린 뒤 이 셀을 다시 실행 (AIST만 먼저 돌려도 됨)')"""

INSTALL = f"""# GVHMR 설치 (약 10분). 코랩 기본 파이썬과 섞이지 않게 파이썬 3.10 환경을 따로 만든다
%cd /content
!test -d GVHMR || git clone -q https://github.com/zju3dv/GVHMR
!cd GVHMR && git checkout -q {GVHMR_COMMIT}
!pip -q install uv
!test -d /content/gvhmr_env || uv venv -q --seed --python 3.10 /content/gvhmr_env
# chumpy는 설치 스크립트가 pip을 직접 불러서, 빌드 격리를 끄고 먼저 깔아야 한다 (안 그러면 requirements 전체가 실패함)
!{{PY}} -m pip -q install "setuptools<81" wheel numpy==1.23.5 scipy six
!{{PY}} -m pip -q install --no-build-isolation chumpy
!cd GVHMR && {{PY}} -m pip -q install -r requirements.txt && {{PY}} -m pip -q install -e .
!{{PY}} -c "import torch, pytorch3d, smplx, chumpy; print('torch', torch.__version__, '| GPU', torch.cuda.is_available(), '| pytorch3d', pytorch3d.__version__)\""""

MODELS = """# SMPL·SMPL-X 파일을 GVHMR이 읽는 자리와 이름으로 복사 (드라이브의 원본은 그대로 둔다)
import shutil
for dst, src in found.items():
    d = GVHMR / 'inputs/checkpoints/body_models' / dst
    d.parent.mkdir(parents=True, exist_ok=True)
    if not d.exists():
        shutil.copy(src, d)
    print(f"{d.relative_to(GVHMR)}  ({d.stat().st_size / 1e6:.0f}MB)")"""

CKPT = f"""# 가중치 받기 (약 5.5GB, 5분쯤). 받은 뒤 sha256으로 파일이 맞는지 확인한다
import hashlib, subprocess
CKPTS = {json.dumps(CKPTS)}
HF = 'https://huggingface.co/camenduru/GVHMR/resolve/{HF_REV}/'

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()

def good(path, size, digest):
    return path.exists() and path.stat().st_size == size and sha256(path) == digest

need = []
for rel, size, digest in CKPTS:
    dst = GVHMR / 'inputs/checkpoints' / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not good(dst, size, digest):
        subprocess.run(['wget', '-q', '-c', '-O', str(dst), HF + rel.replace('=', '%3D')])
    ok = good(dst, size, digest)
    print(f"{{'확인' if ok else '실패'}}  {{rel}}")
    if not ok:
        need.append((rel, size, digest))

if need:   # Hugging Face에서 안 받아지면 GVHMR 공식 구글 드라이브 폴더에서
    !pip -q install gdown
    !gdown -q --folder {OFFICIAL_DRIVE} -O /content/gvhmr_official
    for rel, size, digest in need:
        hits = list(Path('/content/gvhmr_official').rglob(Path(rel).name))
        dst = GVHMR / 'inputs/checkpoints' / rel
        if hits:
            shutil.copy(hits[0], dst)
        print(f"{{'확인' if good(dst, size, digest) else '실패 → 공식 드라이브에서 직접 받아 MoCap에 올린 뒤 이 자리에 복사'}}  {{rel}}")"""

TEST = """# 먼저 영상 하나만 돌려서 되는지 확인 (처음에는 모델을 올리느라 1~2분 더 걸림)
!cd {GVHMR} && {PY} gvhmr_batch.py --videos "{VIDEOS}" --out "{OUT}" --limit 1"""

RUN = """# 내 영상 (이미 된 것은 건너뜀). sources.csv에서 쓰지 않기로 한 영상(use=no)은 분류기 실험에 안 들어가므로 뺀다
# 무료 코랩은 GPU 사용 시간이 정해져 있어 중간에 끊길 수 있다. 끊기면 다음 날 이 노트북을 처음부터 다시 실행하면 이어서 한다
SKIP = '%s'
!cd {GVHMR} && {PY} gvhmr_batch.py --videos "{VIDEOS}" --out "{OUT}" --skip {SKIP}"""

AIST = """# (선택) AIST++ 30시퀀스의 정면 카메라(c01) 영상을 받아서 처리 → MoCap/gvhmr_out/aist/
# 영상은 AIST Dance Video Database 것이다 (연구용 무료, 재배포 금지, 사용 전 신청서 작성: https://aistdancedb.ongaaccel.jp/terms_of_use/)
AIST_SEQS = '''%s'''.split()
if RUN_AIST:
    aist_dir = Path('/content/aist_videos/aist')
    aist_dir.mkdir(parents=True, exist_ok=True)
    for seq in AIST_SEQS:
        name = seq.replace('_cAll_', '_c01_') + '.mp4'
        if not (aist_dir / name).exists() and not (OUT / 'aist' / name).with_suffix('.npz').exists():
            subprocess.run(['wget', '-q', '-O', str(aist_dir / name), 'https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M/' + name])
    print(len(list(aist_dir.glob('*.mp4'))), '개 받음')
    !cd {GVHMR} && {PY} gvhmr_batch.py --videos /content/aist_videos --out "{OUT}\""""

DONE = """# 결과 확인
import csv
done = sorted(p for p in OUT.rglob('*.npz') if not p.name.endswith('.tmp.npz'))
print(f"npz {len(done)}개 → {OUT}")
for d in sorted({p.parent for p in done}):
    print(f"  {d.relative_to(OUT)}: {sum(p.parent == d for p in done)}개")
if (OUT / 'log.csv').exists():
    rows = list(csv.DictReader(open(OUT / 'log.csv')))
    sec, fr = sum(float(r['seconds']) for r in rows), sum(int(r['frames']) for r in rows)
    print(f"처리 시간 합계 {sec / 60:.1f}분, {fr}프레임 ({fr / max(sec, 1):.1f} 프레임/초)")
print("\\n다음: 드라이브의 MoCap/gvhmr_out 폴더를 내려받아 저장소의 data/gvhmr_out/ 에 두고  python s18_hmr_to_mediapipe.py")"""


SYNC = """# 결과를 드라이브에 확실히 올리기 + 직접 내려받기
# 코랩 화면의 파일 목록에 보여도 드라이브 서버에는 아직 안 올라간 경우가 있다 (오래 돌리면 드라이브 연결이 끊긴 채 임시 저장만 됨).
# 이 셀은 (1) 결과를 zip으로 묶어 브라우저로 내려받고 (2) 드라이브에 밀린 것을 마저 올린다. 런타임을 끄기 전에 꼭 실행한다.
import shutil
from google.colab import files
n = len([p for p in OUT.rglob('*.npz') if not p.name.endswith('.tmp.npz')])
shutil.make_archive('/content/gvhmr_out', 'zip', OUT)
print(f"npz {n}개를 묶음 → gvhmr_out.zip (저장소의 data/gvhmr_out/ 에 풀면 됨)")
files.download('/content/gvhmr_out.zip')
drive.flush_and_unmount()
print('드라이브 올리기 끝. drive.google.com 에서 MoCap/gvhmr_out/train 폴더가 보이는지 확인')"""


def main():
    batch = (ROOT / "colab" / "gvhmr_batch.py").read_text(encoding="utf-8")
    subset = (ROOT / "data" / "aist_gt" / "subset.txt").read_text().strip()
    import csv
    unused = [r["video_id"] for r in csv.DictReader(open(ROOT / "sources.csv", encoding="utf-8")) if r["use"] != "yes"]
    cells = [
        cell(INTRO, "markdown"),
        cell("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        cell(MOUNT), cell(INSTALL), cell(MODELS), cell(CKPT),
        cell("%%writefile /content/GVHMR/gvhmr_batch.py\n" + batch),
        cell(TEST), cell(RUN % " ".join(unused)), cell(AIST % subset), cell(DONE), cell(SYNC),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = ROOT / "colab" / "gvhmr_extract.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
