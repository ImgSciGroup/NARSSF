import numpy as np
import cv2 as cv
for k in range(1):
    originalimg = cv.imread("D:\Paper04-20230615\Data\Huston\Houston(60,40,20).tif")

    img = cv.cvtColor(originalimg, cv.COLOR_BGR2GRAY)
    cluster_num = 15
    maxiter = 2

    img_double = np.array(img, dtype=np.float64)

    label = cv.imread("D:\Paper04-20230615\Experiment3\Houston\Huston_3_T1=5_T2=100_iter=0.bmp", 0)

    iter = 0

    f_u = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0]).reshape(3, 3)
    f_d = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0]).reshape(3, 3)
    f_l = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0]).reshape(3, 3)
    f_r = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0]).reshape(3, 3)
    f_ul = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0]).reshape(3, 3)
    f_ur = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0]).reshape(3, 3)
    f_dl = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0]).reshape(3, 3)
    f_dr = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1]).reshape(3, 3)

    while iter < maxiter:
        iter = iter + 1
        print(iter)

        label_u = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_u)
        label_d = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_d)
        label_l = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_l)
        label_r = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_r)
        label_ul = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_ul)
        label_ur = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_ur)
        label_dl = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_dl)
        label_dr = cv.filter2D(np.array(label, dtype=np.uint8), -1, f_dr)
        m, n = label.shape
        p_c = np.zeros((cluster_num, m, n))

        for i in range(cluster_num):
            label_i = (i + 1) * np.ones((m, n))
            u_T = 1 * np.logical_not(label_i - label_u)
            d_T = 1 * np.logical_not(label_i - label_d)
            l_T = 1 * np.logical_not(label_i - label_l)
            r_T = 1 * np.logical_not(label_i - label_r)
            ul_T = 1 * np.logical_not(label_i - label_ul)
            ur_T = 1 * np.logical_not(label_i - label_ur)
            dl_T = 1 * np.logical_not(label_i - label_dl)
            dr_T = 1 * np.logical_not(label_i - label_dr)
            temp = u_T + d_T + l_T + r_T + ul_T + ur_T + dl_T + dr_T

            p_c[i, :] = (1.0 / 8) * temp

        p_c[p_c == 0] = 0.001

        mu = np.zeros((1, cluster_num))
        sigma = np.zeros((1, cluster_num))
        for i in range(cluster_num):
            index = np.where(label == (i + 1))
            data_c = img[index]
            mu[0, i] = np.mean(data_c)
            sigma[0, i] = np.var(data_c)

        p_sc = np.zeros((cluster_num, m, n))
        one_a = np.ones((m, n))

        for j in range(cluster_num):
            MU = mu[0, j] * one_a
            p_sc[j, :] = (1.0 / np.sqrt(2 * np.pi * sigma[0, j])) * np.exp(-1. * ((img - MU) ** 2) / (2 * sigma[0, j]))

        X_out = np.log(p_c) + np.log(p_sc)
        label_c = X_out.reshape(cluster_num, m * n)
        label_c_t = label_c.T
        label_m = np.argmax(label_c_t, axis=1)
        label_m = label_m + np.ones(label_m.shape)
        label = label_m.reshape(m, n)

    #label = label - np.ones(label.shape)  # 为了出现0
    #lable_w = 35 * label  # 此处做法只能显示两类，一类用0表示另一类用255表示

    cv.imwrite('D:\Paper04-20230615\Experiment3\Houston\Huston_3_T1=5_T2=100_iter=0_after.bmp', label)




# img = cv.imread("D:\Paper02_20221101-SpaceAnd_spectrum_Classification\Experiment1_Ourmethod\Scale32\Scale32_Space_spectrum.bmp")
# img1 = np.zeros((img.shape[0], img.shape[1]), np.uint8)
# for i in range(img.shape[0]):
#     for j in range(img.shape[1]):
#         img1[i,j]=img[i,j,0]*40
# cv.imwrite("D:\Paper02_20221101-SpaceAnd_spectrum_Classification\data\Test\originalimg.bmp", img1)


# for k in range(3):
#     img = cv.imread("D:\Paper02_20221101-SpaceAnd_spectrum_Classification\data\Test\label{}.bmp".format(k))
#     img1 = np.zeros((img.shape[0], img.shape[1]), np.uint8)
#     for i in range(img.shape[0]):
#         for j in range(img.shape[1]):
#             img1[i,j]=img[i,j,0]/40
#     cv.imwrite("D:\Paper02_20221101-SpaceAnd_spectrum_Classification\Experiment1_Ourmethod\Scale32\\result{}.bmp".format(k), img1)