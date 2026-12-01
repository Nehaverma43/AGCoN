import os
import numpy as np
import SimpleITK as sitk

flair_name = "_flair.nii.gz"
t1_name = "_t1.nii.gz"
t1ce_name = "_t1ce.nii.gz"
t2_name = "_t2.nii.gz"
mask_name = "_seg.nii.gz"

# --- Data paths --------------------------------------------------------
# EDIT THESE to point at your local raw BraTS data and desired output
# location. Since you already have preprocessed data (matching what
# train.py expects at IMG_PATH/MASK_PATH), you likely don't need to
# re-run this script -- these are here for completeness / reproducing
# the preprocessing from scratch.
bratshgg_path = r"D:\brats2019_raw\MICCAI_BraTS_2019_Data_Training"
outputImg_path = r"D:\Graph-Co-reasoning_AGCoN_v2\gcon_fixed\data\outputImg"
outputMask_path = r"D:\Graph-Co-reasoning_AGCoN_v2\gcon_fixed\data\outputMask"


def makedir(createdDir):
    os.makedirs(createdDir, exist_ok=True)


def file_name_path(file_dir, dir=True, file=False):
    """
    get root path,sub_dirs,all_sub_files
    :param file_dir:
    :return: dir or file
    """
    for root, dirs, files in os.walk(file_dir):
        if len(dirs) and dir:
            print("sub_dirs:", dirs)
            return dirs
        if len(files) and file:
            print("files:", files)
            return files


def normalize(slice, bottom=99, down=1):
    """
    normalize image with mean and std for regionnonzero,and clip the value into range
    """
    b = np.percentile(slice, bottom)
    t = np.percentile(slice, down)
    slice = np.clip(slice, t, b)

    image_nonzero = slice[np.nonzero(slice)]
    if np.std(slice) == 0 or np.std(image_nonzero) == 0:
        return slice
    else:
        tmp = (slice - np.mean(image_nonzero)) / np.std(image_nonzero)
        tmp[tmp == tmp.min()] = -9
        return tmp


def crop_ceter(img, croph, cropw):
    height, width = img[0].shape
    starth = height // 2 - (croph // 2)
    startw = width // 2 - (cropw // 2)
    return img[:, starth:starth + croph, startw:startw + cropw]


def main():
    makedir(outputImg_path)
    makedir(outputMask_path)

    pathhgg_list = file_name_path(bratshgg_path)

    if not pathhgg_list:
        raise RuntimeError(
            f"No patient subfolders found under bratshgg_path={bratshgg_path!r}. "
            "Double-check the path is correct and points at the folder "
            "containing per-patient subfolders."
        )

    for subsetindex in range(len(pathhgg_list)):
        patient_id = str(pathhgg_list[subsetindex])
        brats_subset_path = os.path.join(bratshgg_path, patient_id)

        flair_image = os.path.join(brats_subset_path, patient_id + flair_name)
        t1_image = os.path.join(brats_subset_path, patient_id + t1_name)
        t1ce_image = os.path.join(brats_subset_path, patient_id + t1ce_name)
        t2_image = os.path.join(brats_subset_path, patient_id + t2_name)
        mask_image = os.path.join(brats_subset_path, patient_id + mask_name)

        flair_src = sitk.ReadImage(flair_image, sitk.sitkInt16)
        t1_src = sitk.ReadImage(t1_image, sitk.sitkInt16)
        t1ce_src = sitk.ReadImage(t1ce_image, sitk.sitkInt16)
        t2_src = sitk.ReadImage(t2_image, sitk.sitkInt16)
        mask = sitk.ReadImage(mask_image, sitk.sitkUInt8)

        flair_array = sitk.GetArrayFromImage(flair_src)
        t1_array = sitk.GetArrayFromImage(t1_src)
        t1ce_array = sitk.GetArrayFromImage(t1ce_src)
        t2_array = sitk.GetArrayFromImage(t2_src)
        mask_array = sitk.GetArrayFromImage(mask)

        flair_array_nor = normalize(flair_array)
        t1_array_nor = normalize(t1_array)
        t1ce_array_nor = normalize(t1ce_array)
        t2_array_nor = normalize(t2_array)

        flair_crop = crop_ceter(flair_array_nor, 160, 160)
        t1_crop = crop_ceter(t1_array_nor, 160, 160)
        t1ce_crop = crop_ceter(t1ce_array_nor, 160, 160)
        t2_crop = crop_ceter(t2_array_nor, 160, 160)
        mask_crop = crop_ceter(mask_array, 160, 160)

        print(f"[{subsetindex + 1}/{len(pathhgg_list)}] {patient_id}")

        for n_slice in range(flair_crop.shape[0]):
            if np.max(mask_crop[n_slice, :, :]) != 0:
                maskImg = mask_crop[n_slice, :, :]

                FourModelImageArray = np.zeros((flair_crop.shape[1], flair_crop.shape[2], 4), float)
                FourModelImageArray[:, :, 0] = flair_crop[n_slice, :, :].astype(float)
                FourModelImageArray[:, :, 1] = t1_crop[n_slice, :, :].astype(float)
                FourModelImageArray[:, :, 2] = t1ce_crop[n_slice, :, :].astype(float)
                FourModelImageArray[:, :, 3] = t2_crop[n_slice, :, :].astype(float)

                imagepath = os.path.join(outputImg_path, f"{patient_id}_{n_slice}.npy")
                maskpath = os.path.join(outputMask_path, f"{patient_id}_{n_slice}.npy")
                np.save(imagepath, FourModelImageArray)  # (160,160,4) float
                np.save(maskpath, maskImg)  # (160,160) uint8, values in {0,1,2,4}

    print("Done!")


if __name__ == '__main__':
    main()
