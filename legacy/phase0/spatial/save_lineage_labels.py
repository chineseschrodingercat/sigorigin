"""Export derived NSCLC barcode labels and cross-platform eligibility states."""
import pandas as pd

import analyze_spatial as s

frames = []
for matrix in sorted((s.RAW/"NSCLC").rglob("*cell_feature_matrix.h5")):
    d, genes = s.read_small(matrix)
    labels, epi = s.gate(d,"NSCLC")
    a = d[["depth","segmentation_method","x_centroid","y_centroid","cell_area","nucleus_area"]].copy()
    a["patient"] = matrix.parent.name
    a["frozen_rule"] = pd.Categorical(labels)
    a["epithelial_flag"] = epi
    a["primary_depth_qc"] = a.depth.ge(5)
    frames.append(a.reset_index())
pd.concat(frames,ignore_index=True).to_parquet(s.OUT/"NSCLC_derived_cell_labels.parquet",index=False)

clin = s.CROSS.loc[s.CROSS.tumor_blood_min25.eq(True),["spatial_patient_id","patient_id"]]
contrasts = pd.read_csv(s.OUT/"patient_core_contrasts.tsv",sep="\t")
z = contrasts[contrasts.cohort.eq("CRC") & contrasts.panel.eq("cohort")
              & contrasts.sensitivity.isin(["primary","epithelial_excluded","author_annotations"])]
z=clin.merge(z,left_on="spatial_patient_id",right_on="patient",validate="one_to_many")
z["spatial_qc25"] = z.neut_local.ge(25) & z.other_unique.ge(25)
z[["patient_id","spatial_patient_id","other","sensitivity","neut_local","other_unique","spatial_qc25"]].to_csv(
    s.OUT/"CRC_spatial_single_cell_joint_eligibility.tsv",sep="\t",index=False)
