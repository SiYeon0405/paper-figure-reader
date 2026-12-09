# Paper Figure Reader

논문 PDF에서 그림이나 표를 선택하면 LM Studio의 로컬 모델이 한국어 해설을 생성합니다. 해설 카드를 누르면 PDF에서 해당 영역을 확인할 수 있습니다.

## 설치

Python 3.10 이상과 [LM Studio](https://lmstudio.ai/)가 필요합니다. LM Studio에서 이미지 입력과 JSON 스키마 기반 응답을 지원하는 모델을 로드하세요. Developer 탭에서 로컬 서버를 시작하고 포트를 `1234`로 설정하세요.

```bash
git clone https://github.com/SiYeon0405/paper-figure-reader.git
cd paper-figure-reader
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell에서는 가상 환경 생성과 활성화에 아래 명령을 사용한 뒤 같은 설치 명령을 실행하세요.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 실행

```bash
python paper_reader.py
```

브라우저에서 [http://127.0.0.1:8000](http://127.0.0.1:8000)을 열고 PDF를 선택하세요. 그림이나 표의 영역을 드래그한 뒤 **선택 영역 분석**을 누릅니다.

LM Studio가 비임베딩 모델을 하나만 반환하면 앱에서 해당 모델을 자동 선택합니다. 모델이 여러 개라면 앱을 실행할 터미널에서 `PAPER_MODEL`에 LM Studio의 정확한 모델 ID를 설정하세요. 로컬 서버에서 인증을 활성화한 경우 같은 터미널에서 `LM_STUDIO_API_TOKEN`을 설정하세요.

## Figure 5 시연

1. [Deep Residual Learning for Image Recognition v1](https://arxiv.org/abs/1512.03385v1)에서 PDF를 내려받아 앱에 엽니다.
2. **다음**을 눌러 PDF 6쪽으로 이동합니다. 오른쪽 상단의 Figure 5에서 두 블록과 캡션이 들어오도록 드래그합니다.
3. **분석 방식**에서 **비교 그림 (가로 배열)**을 선택하고 **패널 수**를 **2개**로 설정합니다. **선택 영역 분석**을 누릅니다.
4. 왼쪽 ResNet-34 블록의 `3×3 → 3×3`과 오른쪽 병목 블록의 `1×1 → 3×3 → 1×1` 경로를 비교합니다. 두 블록에서 합산 지점까지 이어지는 shortcut도 확인할 수 있습니다. 해설 카드에 표시된 패널 이름을 누르면 원본에서 대응 위치가 강조됩니다.
