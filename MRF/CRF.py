"""
Adapted from the inference.py to demonstate the usage of the util functions.
"""
import sys
import numpy as np
import pydensecrf.densecrf as dcrf
import cv2
from osgeo import gdal
from skimage import color
# Get im{read,write} from somewhere.
#  try:
    #  from cv2 import imread, imwrite
#  except ImportError:
    #  # Note that, sadly, skimage unconditionally import scipy and matplotlib,
    #  # so you'll need them if you don't have OpenCV. But you probably have them.
    #  from skimage.io import imread, imsave
    #  imwrite = imsave
    # TODO: Use scipy instead.


from skimage.io import imread, imsave
imwrite = imsave
from pydensecrf.utils import unary_from_labels, create_pairwise_bilateral, create_pairwise_gaussian

def read_img(filename):     #读图
    dataset=gdal.Open(filename)

    im_width = dataset.RasterXSize
    im_height = dataset.RasterYSize

    im_geotrans = dataset.GetGeoTransform()
    im_proj = dataset.GetProjection()
    im_data = dataset.ReadAsArray(0,0,im_width,im_height)

    del dataset
    return im_proj,im_geotrans,im_width, im_height,im_data


def write_img(filename, im_proj, im_geotrans, im_data): #写出图
    if 'int8' in im_data.dtype.name:
        datatype = gdal.GDT_Byte
    elif 'int16' in im_data.dtype.name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32

    if len(im_data.shape) == 3:
        im_bands, im_height, im_width = im_data.shape
    else:
        im_bands, (im_height, im_width) = 1,im_data.shape

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(filename, im_width, im_height, im_bands, datatype)

    dataset.SetGeoTransform(im_geotrans)
    dataset.SetProjection(im_proj)

    if im_bands == 1:
        dataset.GetRasterBand(1).WriteArray(im_data)
    else:
        for i in range(im_bands):
            dataset.GetRasterBand(i+1).WriteArray(im_data[i])

    del dataset

def crf(inimage,img_anno):    # inimage为原图    img_anno为预测结果，我的预测结果是0，1，2，3这样，每个数字代表一个类别
        fn_im = inimage
        fn_anno = img_anno
        img = inimage
        anno_rgb = img_anno
        rgb = anno_rgb
        print("=========>>", anno_rgb.shape)
        #rgb= np.argmax(anno_rgb[0],axis=0)
        print("=======>>",rgb.shape)
        print(np.max(rgb), np.min(rgb))
        anno_lbl=rgb
        # img = img[0]
        # img = img.transpose(1, 2, 0)
        colors, labels = np.unique(anno_lbl, return_inverse=True)
        colors = colors[1:]
        colorize = np.empty((len(colors), 3), np.uint8)
        colorize[:,0] = (colors & 0x0000FF)
        colorize[:,1] = (colors & 0x00FF00) >> 8
        colorize[:,2] = (colors & 0xFF0000) >> 16
        # n_labels = len(set(labels.flat))-1
        n_labels = len(set(labels.flat))   #这里我把减1去掉了，因为我的所有数字都代表一个类别，没有背景
        if n_labels <= 1:
            return rgb
        use_2d = False
        if use_2d:
            img = img.astype(int)
            d = dcrf.DenseCRF2D(img.shape[1], img.shape[0], n_labels)
            U = unary_from_labels(labels, n_labels, gt_prob=0.7, zero_unsure=False)
            d.setUnaryEnergy(U)
            d.addPairwiseGaussian(sxy=(3, 3), compat=3, kernel=dcrf.DIAG_KERNEL,    #1.CONST_KERNEL  2.DIAG_KERNEL (the default)  3.FULL_KERNEL
                                normalization=dcrf.NORMALIZE_SYMMETRIC)  #1.NO_NORMALIZATION  2.NORMALIZE_BEFORE 3.NORMALIZE_AFTER 4.NORMALIZE_SYMMETRIC (the default)
            img = counts = np.copy(np.array(img,dtype = np.uint8),order='C')
            d.addPairwiseBilateral(sxy=(80,80), srgb=(13, 13, 13), rgbim=img,
                                compat=10,
                                kernel=dcrf.CONST_KERNEL,
                                normalization=dcrf.NORMALIZE_SYMMETRIC)

        else:
			#这部分比上面的效果好点，建议用这个
            # Example using the DenseCRF class and the util functions
            d = dcrf.DenseCRF(img.shape[1] * img.shape[0], n_labels)

            # get unary potentials (neg log probability)
            U = unary_from_labels(labels, n_labels, gt_prob=0.7, zero_unsure=False)  #zero_unsure=False 0不是背景而是一个类别，所以False
            d.setUnaryEnergy(U)

            # This creates the color-independent features and then add them to the CRF
            feats = create_pairwise_gaussian(sdims=(3, 3), shape=img.shape[:2])
            d.addPairwiseEnergy(feats, compat=3,
                                kernel=dcrf.DIAG_KERNEL,
                                normalization=dcrf.NORMALIZE_SYMMETRIC)

            # This creates the color-dependent features and then add them to the CRF
            feats = create_pairwise_bilateral(sdims=(80, 80), schan=(13, 13, 13),
                                            img=img, chdim=2)
            d.addPairwiseEnergy(feats, compat=10,
                                kernel=dcrf.DIAG_KERNEL,
                                normalization=dcrf.NORMALIZE_SYMMETRIC)

        Q = d.inference(20)


# Find out the most probable class for each pixel.
        MAP = np.argmax(Q, axis=0)

        return MAP.reshape(img.shape[:2])

if __name__ == "__main__":
    img_path = "D:\Paper02_20221101-SpaceAnd_spectrum_Classification\data\Test\Originalimg.png"
    anno = 'D:\Paper02_20221101-SpaceAnd_spectrum_Classification\data\Test\\result.png'

    out = 'D:\Paper02_20221101-SpaceAnd_spectrum_Classification\data\Test\\t_t.tif'

    im_proj,im_geotrans,im_width, im_height,im_data = read_img(img_path)
    img = im_data.transpose(1,2,0)
    print(img.shape)

    im_proj,im_geotrans,im_width, im_height,lab = read_img(anno)

    # dense_crf(img, lab, out, im_proj,im_geotrans)
    arr = crf(img,lab)
    write_img(out, im_proj, im_geotrans, arr)




