import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

excel_file_path = '...'
BASE_PATH_MALE = '...'
BASE_PATH_FEMALE = '...'

NUM_MALE_MICE = 22
NUM_FEMALE_MICE = 24
WEEKS = ['pre', 'post']
SEXES = ['male', 'female']

KEYPOINT_INDICES_FOR_SEGMENTS = [(0, 1), (1, 3), (2, 3), (3, 6), (3, 7), (2, 4), (2, 5), (2, 8)]
NUM_SEGMENTS = len(KEYPOINT_INDICES_FOR_SEGMENTS)
NEW_SEGMENT_NAMES = [
    "nose-head",
    "head-body_center",
    "body_center-anus",
    "body_center-left_forelimb",
    "body_center-right_forelimb",
    "anus-left_hindlimb",
    "anus-right_hindlimb",
    "anus-tail"
]

REF_SEGMENT_NAME = "body_center-anus"
REF_SEGMENT_IDX = NEW_SEGMENT_NAMES.index(REF_SEGMENT_NAME)

SEGMENT_NAMES = NEW_SEGMENT_NAMES[:]
SEGMENT_NAMES[REF_SEGMENT_IDX] += "_REF"

all_lengths = [[ [[] for _ in range(NUM_SEGMENTS)] for _ in range(len(WEEKS))] for _ in range(len(SEXES))]

for sex_idx, sex_label in enumerate(SEXES):
    num_mice = NUM_MALE_MICE if sex_label == 'male' else NUM_FEMALE_MICE
    base_path = BASE_PATH_MALE if sex_label == 'male' else BASE_PATH_FEMALE
    ctrl_label = "Male_CTRL" if sex_label == 'male' else "Female_CTRL"

    for week_idx, week_label in enumerate(WEEKS):
        for mouse_num in range(1, num_mice + 1):
            file_name = f"{week_label}_{ctrl_label} ({mouse_num}).csv"
            file_path = os.path.join(base_path, file_name)
            motion_df = pd.read_csv(file_path, header=None)
            data_df = motion_df.iloc[1:]

            segmentation_file_path  = f"..._{sex_label}_" + ('0' if week_label == 'pre' else '1') + f"wk_ctrl_mouse_{mouse_num}.csv"
            segmentation_df = pd.read_csv(segmentation_file_path)

            cluster_1_bouts = segmentation_df[segmentation_df['cluster'] == 1]
          
            offset = 900
            valid_indices = []
            for _, row in cluster_1_bouts.iterrows():
                start_frame_with_offset = int(row['start_frame']) + offset
                end_frame_with_offset = int(row['end_frame']) + offset
                valid_indices.extend(range(start_frame_with_offset, end_frame_with_offset + 1))
            
            final_indices_to_use = sorted(list(set(valid_indices)))
            final_indices_to_use = [i for i in final_indices_to_use if i in data_df.index]

            filtered_data_df = data_df.loc[final_indices_to_use]

            mouse_segment_lengths_all_frames_list = []
            for kp_pair in KEYPOINT_INDICES_FOR_SEGMENTS:
                j1, j2 = kp_pair
                x1_coords = filtered_data_df.iloc[:, 3*j1].values.astype(float)
                y1_coords = filtered_data_df.iloc[:, 3*j1 + 1].values.astype(float)
                z1_coords = filtered_data_df.iloc[:, 3*j1 + 2].values.astype(float)
                x2_coords = filtered_data_df.iloc[:, 3*j2].values.astype(float)
                y2_coords = filtered_data_df.iloc[:, 3*j2 + 1].values.astype(float)
                z2_coords = filtered_data_df.iloc[:, 3*j2 + 2].values.astype(float)
                segment_lengths = np.sqrt(
                    (x1_coords - x2_coords)**2 +
                    (y1_coords - y2_coords)**2 +
                    (z1_coords - z2_coords)**2
                )
                mouse_segment_lengths_all_frames_list.append(segment_lengths)

            mouse_frames_data_array = np.array(mouse_segment_lengths_all_frames_list).T
            mean_lengths_for_mouse = np.nanmean(mouse_frames_data_array, axis=0)

            for seg_idx in range(NUM_SEGMENTS):
                all_lengths[sex_idx][week_idx][seg_idx].append(mean_lengths_for_mouse[seg_idx])

normalized_growth_ratios = [[[] for _ in range(NUM_SEGMENTS)] for _ in range(len(SEXES))]

for sex_idx, sex_label in enumerate(SEXES):
    num_mice_in_sex = 0
    num_mice_in_sex = len(all_lengths[sex_idx][0][0])

    for mouse_idx in range(num_mice_in_sex):
        ref_seg_pre = all_lengths[sex_idx][0][REF_SEGMENT_IDX][mouse_idx]
        ref_seg_post = all_lengths[sex_idx][1][REF_SEGMENT_IDX][mouse_idx]
        growth_ratio_ref_seg = ref_seg_post / ref_seg_pre

        for seg_idx in range(NUM_SEGMENTS):
            seg_j_pre = all_lengths[sex_idx][0][seg_idx][mouse_idx]
            seg_j_post = all_lengths[sex_idx][1][seg_idx][mouse_idx]
            growth_ratio_seg_j = seg_j_post / seg_j_pre
            normalized_growth_ratios[sex_idx][seg_idx].append(growth_ratio_seg_j / growth_ratio_ref_seg)

with pd.ExcelWriter(excel_file_path) as writer:
    for seg_idx, original_seg_name_in_SEGMENT_NAMES in enumerate(SEGMENT_NAMES):
        seg_name_clean = NEW_SEGMENT_NAMES[seg_idx]

        for sex_idx, sex_label in enumerate(SEXES):
            segment_data_for_this_sex = []
            current_num_mice_this_sex = NUM_MALE_MICE if sex_label == 'male' else NUM_FEMALE_MICE

            for mouse_idx_in_sex_group in range(current_num_mice_this_sex):
                mouse_id = f"{sex_label}_mouse_{mouse_idx_in_sex_group+1}"
                len_pre = all_lengths[sex_idx][0][seg_idx][mouse_idx_in_sex_group]
                len_post = all_lengths[sex_idx][1][seg_idx][mouse_idx_in_sex_group]
                growth_ratio_individual = len_post / len_pre
                norm_growth_ratio = normalized_growth_ratios[sex_idx][seg_idx][mouse_idx_in_sex_group]
                segment_data_for_this_sex.append({
                    'Mouse_ID': mouse_id,
                    'Segment': seg_name_clean,
                    'Pre_Length': len_pre,
                    'Post_Length': len_post,
                    'Segment_Growth_Ratio': growth_ratio_individual,
                    'Normalized_Growth_Ratio': norm_growth_ratio
                })

            if segment_data_for_this_sex:
                df_sex_segment = pd.DataFrame(segment_data_for_this_sex)
                sheet_name_prefix = sex_label
                clean_seg_part_for_sheet = seg_name_clean.replace("/", "-").replace("\\", "-")
                sheet_name = f"{sheet_name_prefix}_{clean_seg_part_for_sheet}"
                sheet_name = sheet_name[:31]
                df_sex_segment.to_excel(writer, sheet_name=sheet_name, index=False)

    raw_lengths_data_long_format = []
    for sex_idx, sex_label in enumerate(SEXES):
        current_num_mice_this_sex = NUM_MALE_MICE if sex_idx == 0 else NUM_FEMALE_MICE
        for mouse_num_overall in range(current_num_mice_this_sex):
            mouse_id = f"{sex_label}_mouse_{mouse_num_overall+1}"
            for week_idx, week_label in enumerate(WEEKS):
                for seg_idx_raw, seg_name_clean_raw in enumerate(NEW_SEGMENT_NAMES):
                    length = all_lengths[sex_idx][week_idx][seg_idx_raw][mouse_num_overall]
                    raw_lengths_data_long_format.append({
                        'Mouse_ID': mouse_id,
                        'Sex': sex_label,
                        'Week': week_label,
                        'Segment': seg_name_clean_raw,
                        'Length': length
                    })
    df_raw_lengths_long = pd.DataFrame(raw_lengths_data_long_format)
    df_raw_lengths_long.to_excel(writer, sheet_name='all_raw_lengths_long_format', index=False)
