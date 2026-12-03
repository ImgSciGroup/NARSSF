import cv2
import os
import numpy as np


resultimg = cv2.imread("D:\Paper02_20221101-SpaceAnd_spectrum_Classification\Experiment1_Ourmethod\Scale32\SCI\Scale32_colorTraditionSCI_Result2.bmp")
gtimg = np.zeros(resultimg.shape[:2], np.uint8)
for i in range(resultimg.shape[0]):
    for j in range(resultimg.shape[1]):
        if resultimg[i][j][0] == 120 and resultimg[i][j][1] == 120 and resultimg[i][j][2] == 120:
            gtimg[i][j] = 1
        if resultimg[i][j][0] == 0 and resultimg[i][j][1] == 255 and resultimg[i][j][2] == 0:
            gtimg[i][j] = 2
        if resultimg[i][j][0] == 0 and resultimg[i][j][1] == 70 and resultimg[i][j][2] == 152:
            gtimg[i][j] = 3
        if resultimg[i][j][0] == 60 and resultimg[i][j][1] == 60 and resultimg[i][j][2] == 60:
            gtimg[i][j] = 4
        if resultimg[i][j][0] == 0 and resultimg[i][j][1] == 64 and resultimg[i][j][2] == 0:
            gtimg[i][j] = 5
        if resultimg[i][j][0] == 177 and resultimg[i][j][1] == 94 and resultimg[i][j][2] == 54:
            gtimg[i][j] = 6

cv2.imwrite('D:\Paper02_20221101-SpaceAnd_spectrum_Classification\Experiment1_Ourmethod\Scale32\SCI\TraditionSCI_Result2.bmp', gtimg)