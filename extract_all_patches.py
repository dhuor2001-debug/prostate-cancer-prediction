import os
import pydicom
import SimpleITK as sitk
import numpy as np
import pandas as pd

train_df = pd.read_csv('data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv')

def get_series_smart(patient_id):
    patient_dir = os.path.join('data', patient_id)
    if not os.path.exists(patient_dir):
        return None
    
    series_map = {}
    for root, dirs, files in os.walk(patient_dir):
        dcm_files = [f for f in files if f.lower().endswith('.dcm')]
        if dcm_files:
            sample_file = os.path.join(root, dcm_files[0])
            try:
                ds = pydicom.dcmread(sample_file, stop_before_pixels=True)
                desc = ds.get('SeriesDescription', 'Unknown')
                series_map[desc] = root
            except Exception as e:
                pass
                
    t2_path = None
    adc_path = None
    dwi_path = None
    
    for desc, path in series_map.items():
        desc_lower = desc.lower()
        if 't2_tse_tra' in desc_lower or 't2_tse_trans' in desc_lower:
            t2_path = path
            break
    if not t2_path:
        for desc, path in series_map.items():
            desc_lower = desc.lower()
            if 't2' in desc_lower and 'tra' in desc_lower and 'loc' not in desc_lower and 'sag' not in desc_lower and 'cor' not in desc_lower:
                t2_path = path
                break
                
    for desc, path in series_map.items():
        desc_lower = desc.lower()
        if 'adc' in desc_lower:
            adc_path = path
            break
            
    for desc, path in series_map.items():
        desc_lower = desc.lower()
        if ('diff' in desc_lower or 'dwi' in desc_lower or 'dyndist' in desc_lower) and 'adc' not in desc_lower and 'bval' not in desc_lower:
            dwi_path = path
            break
    if not dwi_path:
        for desc, path in series_map.items():
            desc_lower = desc.lower()
            if ('diff' in desc_lower or 'dwi' in desc_lower or 'dyndist' in desc_lower or 'bval' in desc_lower) and 'adc' not in desc_lower:
                dwi_path = path
                break
                
    if not t2_path:
        for desc, path in series_map.items():
            if 't2' in desc.lower():
                t2_path = path
                break
    if not adc_path:
        adc_path = dwi_path if dwi_path else t2_path
    if not dwi_path:
        dwi_path = adc_path if adc_path else t2_path
        
    return t2_path, adc_path, dwi_path

def load_sitk_image(folder_path):
    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(folder_path)
    reader.SetFileNames(names)
    return reader.Execute()

def crop_patch_safe(img_array, voxel, patch_size=64):
    x, y, z = voxel
    z = max(0, min(z, img_array.shape[0] - 1))
    slice_img = img_array[z]
    half = patch_size // 2
    h, w = slice_img.shape
    y_start = y - half
    y_end = y + half
    x_start = x - half
    x_end = x + half
    
    pad_y_before = max(0, -y_start)
    pad_y_after = max(0, y_end - h)
    pad_x_before = max(0, -x_start)
    pad_x_after = max(0, x_end - w)
    
    y_start_clamped = max(0, y_start)
    y_end_clamped = min(h, y_end)
    x_start_clamped = max(0, x_start)
    x_end_clamped = min(w, x_end)
    
    crop = slice_img[y_start_clamped:y_end_clamped, x_start_clamped:x_end_clamped]
    
    if pad_y_before > 0 or pad_y_after > 0 or pad_x_before > 0 or pad_x_after > 0:
        crop = np.pad(crop, ((pad_y_before, pad_y_after), (pad_x_before, pad_x_after)), mode='constant', constant_values=0)
        
    return crop

def extract_patches(patient_id, lesion):
    res = get_series_smart(patient_id)
    if not res:
        raise ValueError(f"No series paths found for patient {patient_id}")
    t2_path, adc_path, dwi_path = res
    
    pos = lesion["pos"]
    world_coords = list(map(float, str(pos).split()))
    
    t2_img = load_sitk_image(t2_path)
    adc_img = load_sitk_image(adc_path) if adc_path else None
    dwi_img = load_sitk_image(dwi_path) if dwi_path else None
    
    t2_arr = sitk.GetArrayFromImage(t2_img)
    adc_arr = sitk.GetArrayFromImage(adc_img) if adc_img else t2_arr
    dwi_arr = sitk.GetArrayFromImage(dwi_img) if dwi_img else t2_arr
    
    # Transform coordinates
    voxel_t2 = t2_img.TransformPhysicalPointToIndex(tuple(world_coords))
    
    try:
        voxel_adc = adc_img.TransformPhysicalPointToIndex(tuple(world_coords)) if adc_img else voxel_t2
    except:
        voxel_adc = voxel_t2
        
    try:
        voxel_dwi = dwi_img.TransformPhysicalPointToIndex(tuple(world_coords)) if dwi_img else voxel_t2
    except:
        voxel_dwi = voxel_t2
        
    t2_patch = crop_patch_safe(t2_arr, voxel_t2)
    adc_patch = crop_patch_safe(adc_arr, voxel_adc)
    dwi_patch = crop_patch_safe(dwi_arr, voxel_dwi)
    
    return t2_patch, adc_patch, dwi_patch

print("Starting full patch extraction...")
X = []
y = []
for idx, row in train_df.iterrows():
    try:
        t2_patch, adc_patch, dwi_patch = extract_patches(row['ProxID'], row)
        cnn_input = np.stack([t2_patch, adc_patch, dwi_patch], axis=-1)
        X.append(cnn_input)
        y.append(int(row['ClinSig']))
        if idx % 20 == 0:
            print(f"Processed {idx}/{len(train_df)} lesions...")
    except Exception as e:
        print(f"Error processing lesion {idx} ({row['ProxID']}): {e}")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
print("Extraction complete. X shape:", X.shape, "y shape:", y.shape)

np.savez_compressed('data/extracted_patches.npz', X=X, y=y)
print("Saved to data/extracted_patches.npz")
