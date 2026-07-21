# 3D Tree Reconstruction Pipeline

이 프로젝트는 동일한 나무를 여러 각도에서 촬영한 사진들을 기반으로, 기하학적 및 컴퓨터 비전 알고리즘을 이용해 나무의 기둥(Trunk)과 가지(Branches)의 3D 폴리곤 메쉬(Polygon Mesh) 모델을 복원하는 도구입니다.

---

## 주요 기능 (Features)

1.  **Voxel Carving (기본 모드):**
    *   원형 경로로 촬영된 사진들의 실루엣(Silhouette)을 3D 복셀 그리드(Voxel Grid)로 역투영하여 3D 형태를 조각해 나갑니다.
    *   나무의 잔가지와 텍스처로 인해 특징점 매칭이 어려운 환경에서도 매우 안정적이고 덩어리감 있는 3D 형태를 복원합니다.
2.  **SIFT 기반 Structure-from-Motion (선택 모드):**
    *   특징점 매칭을 시도하여 3D 카메라 위치를 추정하고 3D 점들을 삼각측량(Triangulation)합니다.
3.  **높이 기반 슬라이싱 & 군집화 (Skeletonization):**
    *   복원된 3D 점들을 수직 높이 방향으로 슬라이싱하고, 각 높이 평면 내에서 군집화(Clustering)를 진행하여 가지의 중심점(Node)과 두께(Radius)를 추적합니다.
4.  **테이퍼링 실린더 메쉬 생성 (Mesh Generation):**
    *   추출된 뼈대(Skeleton)의 각 마디를 테이퍼링(끝으로 갈수록 얇아지는) 실린더 형태로 채워 watertight한 3D 메쉬(`output_tree.obj`)를 내보냅니다.
5.  **웹 기반 3D 뷰어:**
    *   Three.js를 사용하여 복원된 결과를 브라우저에서 드래그 앤 드롭으로 간편하게 시각화 및 분석할 수 있습니다.

---

## 설치 방법 (Setup)

가상환경을 만들고 필요한 의존성 라이브러리를 설치합니다.
```bash
# 가상환경 생성 및 활성화
python3 -m venv venv
source venv/bin/activate

# 의존성 패키지 설치
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 실행 방법 (Usage)

### 1. 사진 준비
동일한 나무의 주위를 돌며 일정한 간격(예: 45도 간격으로 총 8장 이상, 권장: 16장 이상)으로 촬영한 사진들을 특정 폴더(예: `input_images`)에 넣어 둡니다.
*   사진 파일명은 알파벳/숫자 순서로 정렬될 수 있도록 정렬해 주세요 (예: `01.jpg`, `02.jpg`...).

### 2. 복원 실행
```bash
# 가상환경이 활성화된 상태에서 실행
python3 reconstruct.py --images_dir <이미지_폴더_경로> --output_model output_tree.obj
```

#### 주요 옵션 설명:
*   `--images_dir`: 이미지 파일들이 저장된 디렉토리 경로 (필수)
*   `--output_model`: 생성된 3D OBJ 모델이 저장될 경로 (기본값: `output_tree.obj`)
*   `--camera_mode`: 카메라 포즈 추정 모드 (`circular` 또는 `sfm`)
    *   `circular` (기본값/권장): 원형으로 돌면서 촬영했다고 가정하고 복셀 카빙을 수행합니다.
    *   `sfm`: SIFT 기반 매칭으로 포즈를 계산합니다.
*   `--voxel_res`: 복셀 해상도 (기본값: `80`, 값이 클수록 더 정밀하지만 연산 속도가 느려집니다)
*   `--slices`: 수직 뼈대 슬라이싱 개수 (기본값: `50`)
*   `--cluster_tolerance`: 가지 분기 및 중심 추적 반경 허용치 (기본값: `0.15`)
*   `--voxel_threshold`: 복셀 판정 비율 (기본값: `0.75`, 즉 75% 이상의 카메라 뷰에서 실루엣 내부에 투영되어야 함)

### 3. 결과 시각화
다음 명령어로 간단한 로컬 웹 서버를 구동합니다:
```bash
python3 -m http.server 8000
```
그 후 브라우저에서 `http://localhost:8000/visualize.html`을 열고, 복원된 `output_tree.obj` 파일을 화면으로 드래그 앤 드롭하면 3D 결과를 인터랙티브하게 확인할 수 있습니다.
