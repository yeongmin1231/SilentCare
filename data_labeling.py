import os
import json
import pandas as pd

# =========================
# JSON 폴더 경로
# =========================
json_folder = "./json_labels"

# =========================
# 데이터 저장 리스트
# =========================
data_list = []

# =========================
# JSON 파일 순회
# =========================
for file_name in os.listdir(json_folder):

    if file_name.endswith(".json"):

        file_path = os.path.join(json_folder, file_name)

        # JSON 읽기
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # =========================
        # 필요한 정보 추출
        # =========================
        row = {

            # metadata
            "scene_id": data["metadata"]["scene_id"],
            "scene_res": data["metadata"]["scene_res"],

            # scene_info
            "scene_loc": data["scene_info"]["scene_loc"],
            "scene_pos": data["scene_info"]["scene_pos"],

            "label": data["scene_info"]["label"],
            "scene_cat_name": data["scene_info"]["scene_cat_name"],
            "fall_type": data["scene_info"]["fall_type"],
            "scene_method": data["scene_info"]["scene_method"],

            "scene_length": data["scene_info"]["scene_length"],
            "cam_num": data["scene_info"]["cam_num"],

            # sensordata
            "fall_start_frame": data["sensordata"]["fall_start_frame"],
            "fall_end_frame": data["sensordata"]["fall_end_frame"],

            # scene_path
            "video_path": data["scene_path"]["video_path"]
        }

        data_list.append(row)

# =========================
# DataFrame 생성
# =========================
df = pd.DataFrame(data_list)

# =========================
# 데이터 확인
# =========================
print(df.head())

# =========================
# CSV 저장
# =========================
df.to_csv("fall_dataset.csv",
          index=False,
          encoding="utf-8-sig")

print("\nCSV 저장 완료!")