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

### 공통 준비

- Windows에서 LM Studio의 **Developer** 탭을 열고 **Local Server**가 `127.0.0.1:1234`에서 **Running**인지 확인하세요. 서버가 중지되어 있으면 포트를 `1234`로 설정하고 시작하세요.
- 같은 탭에서 사용할 모델이 로드되어 상태가 **READY**인지 확인하세요. 모델의 **API Model Identifier**가 `qwen3-vl-4b-instruct`와 다르면 아래 명령의 `PAPER_MODEL` 값을 화면에 표시된 ID로 바꾸세요. 로컬 서버 인증을 켰다면 앱을 실행하는 Windows 환경에 `LM_STUDIO_API_TOKEN`도 설정하세요.

### Windows PowerShell에서 실행

PowerShell에서 `paper_reader.py`가 있는 저장소 폴더로 이동한 뒤 실행하세요.

```powershell
$env:PAPER_MODEL = "qwen3-vl-4b-instruct"
python -u .\paper_reader.py
```

### Ubuntu(WSL) 터미널에서 Windows Python으로 실행

WSL에서 먼저 `paper_reader.py`가 있는 저장소 폴더로 이동하세요. 아래 경로는 개인 환경 예시이므로 자신의 저장소 경로로 바꿔 실행하세요.

```bash
cd '/mnt/c/Users/User/Documents/school/컴퓨터비전/paper-figure-reader'
```

`paper_reader.py`가 있는 저장소 폴더에서 아래 명령을 실행하면 Windows PowerShell을 통해 Windows Python으로 앱을 시작합니다.

```bash
powershell.exe -NoProfile -Command '$env:PAPER_MODEL="qwen3-vl-4b-instruct"; python -u .\paper_reader.py'
```

### 브라우저에서 열기

앱 실행 터미널에 `Uvicorn running`이 표시되면 Windows 브라우저에서 [http://127.0.0.1:8000](http://127.0.0.1:8000)을 여세요. 앱을 사용하는 동안 실행 터미널을 켜 두세요. PDF를 선택하고 그림이나 표의 영역을 드래그한 뒤 **선택 영역 분석**을 누릅니다.

### 문제 해결

- `python: command not found` — WSL에서 `python`을 직접 실행했지만 해당 명령을 찾지 못한 경우입니다. WSL 터미널이라면 위의 `powershell.exe` 명령을 실행했는지 확인하세요.
- `igure-reader$: command not found` — 터미널 프롬프트의 일부까지 붙여 넣으면 Bash가 이를 명령으로 해석합니다. 입력 줄에 코드 블록의 명령만 들어갔는지 확인하세요.
- `ERR_CONNECTION_REFUSED` — 브라우저가 앱 서버에 연결하지 못한 경우입니다. 실행 터미널에 `Uvicorn running`이 표시되고 터미널이 열려 있는지, Windows 브라우저 주소가 `http://127.0.0.1:8000`인지 확인하세요.

## Figure 5 시연

1. [Deep Residual Learning for Image Recognition v1](https://arxiv.org/abs/1512.03385v1)에서 PDF를 내려받아 앱에 엽니다.
2. **다음**을 눌러 PDF 6쪽으로 이동합니다. 오른쪽 상단의 Figure 5에서 두 블록과 캡션이 들어오도록 드래그합니다.
3. **분석 방식**에서 **비교 그림 (가로 배열)**을 선택하고 **패널 수**를 **2개**로 설정합니다. **선택 영역 분석**을 누릅니다.
4. 왼쪽 ResNet-34 블록의 `3×3 → 3×3`과 오른쪽 병목 블록의 `1×1 → 3×3 → 1×1` 경로를 비교합니다. 두 블록에서 합산 지점까지 이어지는 shortcut도 확인할 수 있습니다. 해설 카드에 표시된 패널 이름을 누르면 원본에서 대응 위치가 강조됩니다.
