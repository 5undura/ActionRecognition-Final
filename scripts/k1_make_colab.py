"""
[K1-colab] 구글 코랩에서 Kimodo 동작 생성을 돌리는 노트북 만들기

GPU로 돌릴 경우를 위해 만들어 둔 노트북이다. 보고서에 쓴 동작(K1의 60개, K4의 추가 60개)은 모두 CPU로 만들었다 (docs/experiment_log.md).

코랩 무료 GPU(T4, 15GB)로 Kimodo 본체(3GB 이하)를 돌린다. 문장 벡터(text_emb.npz)는 k0_encode_prompts.py로
미리 만들어 노트북 안에 넣어 두므로, 코랩에서는 Llama도, Hugging Face 로그인도 필요 없다.
노트북은 이 저장소의 k1_generate_kimodo.py 코드를 그대로 넣어 쓴다 (비공개 저장소를 코랩에서 clone할 필요 없음).

사용: python k1_make_colab.py  → ../colab/kimodo_generate.ipynb
코랩: 파일 → 노트북 업로드 → 런타임 유형 T4 GPU → 모두 실행 → 마지막 셀이 kimodo_raw.zip을 내려받음
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main():
    emb = ROOT / "data" / "kimodo_raw" / "text_emb.npz"
    b64 = base64.b64encode(emb.read_bytes()).decode()
    k1 = (ROOT / "scripts" / "k1_generate_kimodo.py").read_text(encoding="utf-8")
    cells = [
        cell("# Kimodo로 발차기 동작 만들기 (코랩)\n\n"
             "1. 메뉴에서 런타임 유형을 T4 GPU로 바꾼다\n"
             "2. 런타임 메뉴에서 모두 실행\n"
             "3. 마지막 셀이 `kimodo_raw.zip`을 내려받으면 끝 (약 20~40분)\n\n"
             "문장 벡터는 미리 만들어 이 노트북에 넣어 두었으므로 Hugging Face 로그인은 필요 없다.", "markdown"),
        cell("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        cell("!pip -q install git+https://github.com/nv-tlabs/kimodo.git"),
        cell("import base64, pathlib\n"
             "pathlib.Path('data/kimodo_raw').mkdir(parents=True, exist_ok=True)\n"
             f"b64 = '{b64}'\n"
             "pathlib.Path('data/kimodo_raw/text_emb.npz').write_bytes(base64.b64decode(b64))\n"
             "print('문장 벡터 준비됨')"),
        cell("%%writefile k1_generate_kimodo.py\n" + k1),
        cell("# 먼저 하나만 만들어서 되는지 확인\n"
             "!python k1_generate_kimodo.py --only roundhouse_kick --samples 1 --out data/kimodo_test --emb data/kimodo_raw/text_emb.npz"),
        cell("# 전부 만들기: 3클래스 × 문장 4개 × 5개 = 60개\n"
             "!python k1_generate_kimodo.py --samples 5 --out data/kimodo_raw"),
        cell("!cd data && zip -qr ../kimodo_raw.zip kimodo_raw && cd .. && ls -la kimodo_raw.zip\n"
             "from google.colab import files\n"
             "files.download('kimodo_raw.zip')"),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = ROOT / "colab" / "kimodo_generate.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
