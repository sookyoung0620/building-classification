# ============================================================
# load.py : 클래스 이름 + 테스트 이미지 경로 읽기 (run.py 용)
# ============================================================
import glob
import os

CLASS_NAMES = ["B01", "B02", "B03", "B04", "B05"]   # B01 과학도서관, B02 아산이학관, B03 미래융합기술관, B04 정운오 IT 교양관, B05 생명과학관 서관

#폴더 안에 있는 jpg 경로를 정렬해서 반환
def load_test_images(test_dir):
    return sorted(glob.glob(os.path.join(test_dir, "*.jpg")))
