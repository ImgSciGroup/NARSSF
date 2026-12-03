#单独测试生成psi，sci，ratio，var特征，先看看效果，选特征，后面集中融合
import numpy as np
import cv2
import matplotlib.pyplot as plt
import time
import linecache
from sklearn.svm import SVC
import math

# def Space_spect_feature(image, radius, sigma_color, sigma_space):
#     H, W, C = image.shape[0], image.shape[1], image.shape[2]
#     output_image = image.copy()
#     for i in range(radius, H - radius):
#         for j in range(radius, W - radius):
#             for k in range(C):
#                 weight_sum = 0.0
#                 pixel_sum = 0.0
#                 for x in range(-radius, radius + 1):
#                     for y in range(-radius, radius + 1):
#                         # 空间域权重
#                         spatial_weight = -(x ** 2 + y ** 2) / (2 * (sigma_space ** 2))
#                         # 颜色域权重
#                         color_weight = -(int(image[i][j][k]) - int(image[i + x][j + y][k])) ** 2 / (2 * (sigma_color ** 2))
#                         # 像素整体权重
#                         weight = np.exp(spatial_weight + color_weight)
#                         # 求权重和，用于归一化
#                         weight_sum += weight
#                         pixel_sum += (weight * image[i + x][j + y][k])
#                 # 归一化后的像素值
#                 value = pixel_sum / weight_sum
#                 output_image[i][j][k] = value
#     cv2.imwrite("..\data\paviaU\Space_spect_feature_3.bmp", output_image.astype(np.uint8))
#     return output_image.astype(np.uint8)
#
#
# def Areagrow(Seed, Originalimg):#每类上一次增加的全部种子
#
#     resultseed = []
#     grayimg = cv2.cvtColor(Originalimg, cv2.COLOR_BGR2GRAY)
#     directs = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
#     visited = np.zeros(grayimg.shape, np.uint8)
#     resultseed.append(Seed[0])
#     count=0
#     while len(Seed):
#         seed = Seed.pop(0)
#         x = seed[0]
#         y = seed[1]
#         # visit point (x,y)
#         visited[x][y] = 1
#         for direct in directs:
#             cur_x = x + direct[0]
#             cur_y = y + direct[1]
#             # 非法
#             if cur_x < 0 or cur_y < 0 or cur_x >= visited.shape[0] or cur_y >= visited.shape[1]:
#                 continue
#                 # 没有访问过且属于同一目标
#             if (not visited[cur_x][cur_y]) and math.fabs(int(grayimg[cur_x][cur_y]) - int(grayimg[x][y])) <= 5:
#                 visited[cur_x][cur_y] = 1
#                 Seed.append([cur_x, cur_y])
#                 resultseed.append([cur_x,cur_y])
#                 count = count + 1
#
#
#         if count>50:
#             break
#     # visited1 = np.zeros(grayimg.shape, np.uint8)
#     # for i in range(visited.shape[0]):
#     #     for j in range(visited.shape[1]):
#     #         if visited[i,j]==1:
#     #             visited1[i,j]=255
#     # cv2.imshow("visited", visited1)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
#     #获取区域每层均值特征
#     seedfeature1 = []
#     seedfeature2 = []
#     seedfeature3 = []
#     for i in range(len(resultseed)):
#         x, y = resultseed[i][0], resultseed[i][1]
#         seedfeature1.append(Originalimg[x, y, 0])
#         seedfeature2.append(Originalimg[x, y, 1])
#         seedfeature3.append(Originalimg[x, y, 2])
#     Areagrow_average_feature = [round(sum(seedfeature1)/len(seedfeature1), 2), round(sum(seedfeature2)/len(seedfeature2), 2), round(sum(seedfeature3)/len(seedfeature3), 2)]
#
#     return Areagrow_average_feature
#
#
#
#
# def Get_intrinal_sample(Path, Classnumber):
#     M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9 = [[] for x in range(Classnumber)]  # 放坐标[x,y]
#
#     trainsample = []
#     traintxt = open(Path, 'r')
#     txtnumber = len(traintxt.readline())
#     with open(Path, 'r') as train:
#         for j in range(1, len(open(Path).readlines()) + 1):
#             lindata = linecache.getline(Path, j)
#             data_label, data_x, data_y = int(lindata.split(',')[0]), int(lindata.split(',')[1]), int(lindata.split(',')[2])
#             locals()['M0directgroup{0}'.format(data_label)].append([data_x, data_y])
#     return M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup6, M0directgroup8, M0directgroup9
#
#
#
#
# def Svmgroungtruthmap(Direction1, Direction2, Direction3, Direction4, Direction5, Direction6, Direction7, Direction8, Direction9, Img, Classnumber, Areagrow_average_featuremap, T2):
#     Grayimg = cv2.cvtColor(Img, cv2.COLOR_BGR2GRAY)
#     # PSImap = cv2.imread("..\..\..\data\Scale32\PSI\PSI\PSI.bmp")
#     #PSI_ratio = cv2.imread("..\..\..\data\Scale32\PSI\PSI\PSI_Width.bmp")
#     SCImap = cv2.imread("..\..\..\data\Paviau\SCI\T1=5_influence of T2\SCI_T1=5_T2={}.bmp".format(T2))
#
#     feature = []
#     label = []
#     for i in range(1, Classnumber+1):
#         for j in range(len(locals()['Direction{0}'.format(i)])):
#             x = locals()['Direction{0}'.format(i)][j][0]
#             y = locals()['Direction{0}'.format(i)][j][1]
#             feature.append([Areagrow_average_featuremap[x][y][0], Areagrow_average_featuremap[x][y][1], Areagrow_average_featuremap[x][y][2], SCImap[x][y][0]])
#             # feature.append([Img[x][y][0], Img[x][y][1], Img[x][y][2]])
#             label.append(i)
#     print(".................................")
#     svc = SVC(C=30, degree=3, kernel='rbf', gamma=0.001, probability=True)
#     svc.fit(feature, label)
#
#     resultgroundtruthimg = np.zeros((Img.shape[0], Img.shape[1]), dtype=np.uint8)
#     probabilitymap = np.zeros((Img.shape[0], Img.shape[1], Classnumber), dtype=np.float)
#
#     combationimg = np.zeros((Img.shape[0], Img.shape[1], 4), np.uint8)
#     combationimg[:, :, 0:3] = Areagrow_average_featuremap
#     combationimg[:, :, 3] = SCImap[:, :, 0]
#
#     img_reshape = combationimg.reshape([combationimg.shape[0] * combationimg.shape[1], combationimg.shape[2]])
#     for i in range(len(img_reshape)):
#         predict = svc.predict([img_reshape[i]])
#         resultgroundtruthimg[int(i / Img.shape[1])][i % Img.shape[1]] = predict
#         probability = svc.predict_proba([img_reshape[i]])
#         probabilitymap[int(i / Img.shape[1])][i % Img.shape[1]][:] = probability
#     Finalprobabilitymap = np.zeros((Img.shape[0], Img.shape[1], Classnumber), dtype=np.float)
#
#     for i in range(probabilitymap.shape[2]):
#         probabilitymap_band = probabilitymap[:,:,i]
#         cv2.imwrite("..\..\..\Experiment4_T2\Paviau\\SCI_probabilitymap_band_{}_{}.bmp".format(i, T2), probabilitymap_band*255)
#         img = cv2.imread("..\..\..\Experiment4_T2\Paviau\\SCI_probabilitymap_band_{}_{}.bmp".format(i, T2), flags=1)
#
#         imgGuidedFilter = cv2.ximgproc.guidedFilter(Grayimg, img, 10, 2, -1)
#         Finalprobabilitymap[:, :, i] = imgGuidedFilter[:, :, 0] / 255
#         cv2.imwrite('..\..\..\Experiment4_T2\Paviau\SCI_Filterprobabilitymap_band_{}_{}.bmp'.format(i, T2), imgGuidedFilter)
#
#     cv2.imwrite("..\..\..\Experiment4_T2\Paviau\\originalsvm_Scale32_T2={}.bmp".format(T2), resultgroundtruthimg)
#     return Finalprobabilitymap
#
# if __name__ == '__main__':
#     img = cv2.imread("..\..\..\data\Paviau\paviaU(60,27,17).tif")
#
#     height, width, channel = img.shape[:3]
#     featuremap = np.zeros(img.shape, np.float)
#     for i in range(height):
#         for j in range(width):
#             Growseed = Areagrow([[i, j]], img)
#             featuremap[i, j, :] = Growseed
#     print(featuremap.shape)
#     print(featuremap)
#
#
#     path = '..\..\..\data\TrainSample2\paviau1.txt'
#
#     classnumber = 9
#     M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9 = Get_intrinal_sample(path, classnumber)
#     T2 = [30, 50, 100, 250, 400, 900, 2500, 5000, 10000, 22500, 32000, 40000, 50000]
#     for k in range(len(T2)):
#
#         #后续可进行扩充
#         Finalprobabilitymap = Svmgroungtruthmap(M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9, img, classnumber, featuremap, T2[k])
#
#         print(Finalprobabilitymap.shape)
#         #投票
#         Resultmap = np.zeros((img.shape[0], img.shape[1]), np.uint8)
#         for i in range(Finalprobabilitymap.shape[0]):
#             for j in range(Finalprobabilitymap.shape[1]):
#                 Array = []
#                 for band in range(Finalprobabilitymap.shape[2]):
#                     Array.append(Finalprobabilitymap[i,j,band])
#                     maxindex = Array.index(max(Array))
#                     Resultmap[i,j] = maxindex+1
#         print(Resultmap)
#         cv2.imwrite('..\..\..\Experiment4_T2\Paviau\\SCI_Result_T2={}.bmp'.format(T2[k]), Resultmap)




#单独测试生成psi，sci，ratio，var特征，先看看效果，选特征，后面集中融合
import numpy as np
import cv2
import matplotlib.pyplot as plt
import time
import linecache
from sklearn.svm import SVC
import math

def Space_spect_feature(image, radius, sigma_color, sigma_space):
    H, W, C = image.shape[0], image.shape[1], image.shape[2]
    output_image = image.copy()
    for i in range(radius, H - radius):
        for j in range(radius, W - radius):
            for k in range(C):
                weight_sum = 0.0
                pixel_sum = 0.0
                for x in range(-radius, radius + 1):
                    for y in range(-radius, radius + 1):
                        # 空间域权重
                        spatial_weight = -(x ** 2 + y ** 2) / (2 * (sigma_space ** 2))
                        # 颜色域权重
                        color_weight = -(int(image[i][j][k]) - int(image[i + x][j + y][k])) ** 2 / (2 * (sigma_color ** 2))
                        # 像素整体权重
                        weight = np.exp(spatial_weight + color_weight)
                        # 求权重和，用于归一化
                        weight_sum += weight
                        pixel_sum += (weight * image[i + x][j + y][k])
                # 归一化后的像素值
                value = pixel_sum / weight_sum
                output_image[i][j][k] = value
    cv2.imwrite("..\data\paviaU\Space_spect_feature_3.bmp", output_image.astype(np.uint8))
    return output_image.astype(np.uint8)


def Areagrow(Seed, Originalimg):#每类上一次增加的全部种子

    resultseed = []
    grayimg = cv2.cvtColor(Originalimg, cv2.COLOR_BGR2GRAY)
    directs = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
    visited = np.zeros(grayimg.shape, np.uint8)
    resultseed.append(Seed[0])
    count=0
    while len(Seed):
        seed = Seed.pop(0)
        x = seed[0]
        y = seed[1]
        # visit point (x,y)
        visited[x][y] = 1
        for direct in directs:
            cur_x = x + direct[0]
            cur_y = y + direct[1]
            # 非法
            if cur_x < 0 or cur_y < 0 or cur_x >= visited.shape[0] or cur_y >= visited.shape[1]:
                continue
                # 没有访问过且属于同一目标
            if (not visited[cur_x][cur_y]) and math.fabs(int(grayimg[cur_x][cur_y]) - int(grayimg[x][y])) <= 5:
                visited[cur_x][cur_y] = 1
                Seed.append([cur_x, cur_y])
                resultseed.append([cur_x,cur_y])
                count = count + 1


        if count>50:
            break
    # visited1 = np.zeros(grayimg.shape, np.uint8)
    # for i in range(visited.shape[0]):
    #     for j in range(visited.shape[1]):
    #         if visited[i,j]==1:
    #             visited1[i,j]=255
    # cv2.imshow("visited", visited1)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    #获取区域每层均值特征
    seedfeature1 = []
    seedfeature2 = []
    seedfeature3 = []
    for i in range(len(resultseed)):
        x, y = resultseed[i][0], resultseed[i][1]
        seedfeature1.append(Originalimg[x, y, 0])
        seedfeature2.append(Originalimg[x, y, 1])
        seedfeature3.append(Originalimg[x, y, 2])
    Areagrow_average_feature = [round(sum(seedfeature1)/len(seedfeature1), 2), round(sum(seedfeature2)/len(seedfeature2), 2), round(sum(seedfeature3)/len(seedfeature3), 2)]

    return Areagrow_average_feature




def Get_intrinal_sample(Path, Classnumber):
    M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9 = [[] for x in range(Classnumber)]  # 放坐标[x,y]

    trainsample = []
    traintxt = open(Path, 'r')
    txtnumber = len(traintxt.readline())
    with open(Path, 'r') as train:
        for j in range(1, len(open(Path).readlines()) + 1):
            lindata = linecache.getline(Path, j)
            data_label, data_x, data_y = int(lindata.split(',')[0]), int(lindata.split(',')[1]), int(lindata.split(',')[2])
            locals()['M0directgroup{0}'.format(data_label)].append([data_x, data_y])
    return M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9




def Svmgroungtruthmap(Direction1, Direction2, Direction3, Direction4, Direction5, Direction6, Direction7, Direction8, Direction9, Img, Classnumber, Areagrow_average_featuremap, T2):
    Grayimg = cv2.cvtColor(Img, cv2.COLOR_BGR2GRAY)
    # PSImap = cv2.imread("..\..\..\data\Scale32\PSI\PSI\PSI.bmp")
    #PSI_ratio = cv2.imread("..\..\..\data\Scale32\PSI\PSI\PSI_Width.bmp")
    SCImap = cv2.imread("..\..\..\data\Paviau\SCI\T2=best_influence of T1\SCI_T1={}_T2=best.bmp".format(T2))

    feature = []
    label = []
    for i in range(1, Classnumber+1):
        for j in range(len(locals()['Direction{0}'.format(i)])):
            x = locals()['Direction{0}'.format(i)][j][0]
            y = locals()['Direction{0}'.format(i)][j][1]
            feature.append([Areagrow_average_featuremap[x][y][0], Areagrow_average_featuremap[x][y][1], Areagrow_average_featuremap[x][y][2], SCImap[x][y][0]])
            # feature.append([Img[x][y][0], Img[x][y][1], Img[x][y][2]])
            label.append(i)
    print(".................................")
    svc = SVC(C=30, degree=3, kernel='rbf', gamma=0.001, probability=True)
    svc.fit(feature, label)

    resultgroundtruthimg = np.zeros((Img.shape[0], Img.shape[1]), dtype=np.uint8)
    probabilitymap = np.zeros((Img.shape[0], Img.shape[1], Classnumber), dtype=np.float)

    combationimg = np.zeros((Img.shape[0], Img.shape[1], 4), np.uint8)
    combationimg[:, :, 0:3] = Areagrow_average_featuremap
    combationimg[:, :, 3] = SCImap[:, :, 0]

    img_reshape = combationimg.reshape([combationimg.shape[0] * combationimg.shape[1], combationimg.shape[2]])
    for i in range(len(img_reshape)):
        predict = svc.predict([img_reshape[i]])
        resultgroundtruthimg[int(i / Img.shape[1])][i % Img.shape[1]] = predict
        probability = svc.predict_proba([img_reshape[i]])
        probabilitymap[int(i / Img.shape[1])][i % Img.shape[1]][:] = probability
    Finalprobabilitymap = np.zeros((Img.shape[0], Img.shape[1], Classnumber), dtype=np.float)

    for i in range(probabilitymap.shape[2]):
        probabilitymap_band = probabilitymap[:,:,i]
        cv2.imwrite("..\..\..\Experiment6_T1\Paviau\\SCI_probabilitymap_band_{}_{}.bmp".format(i, T2), probabilitymap_band*255)
        img = cv2.imread("..\..\..\Experiment6_T1\Paviau\\SCI_probabilitymap_band_{}_{}.bmp".format(i,T2), flags=1)

        imgGuidedFilter = cv2.ximgproc.guidedFilter(Grayimg, img, 10, 2, -1)
        Finalprobabilitymap[:, :, i] = imgGuidedFilter[:, :, 0] / 255
        cv2.imwrite('..\..\..\Experiment6_T1\Paviau\\SCI_Filterprobabilitymap_band_{}_{}.bmp'.format(i, T2), imgGuidedFilter)

    cv2.imwrite("..\..\..\Experiment6_T1\Paviau\\originalsvm_Paviau_Space_spectrum2_{}.bmp".format(T2), resultgroundtruthimg)
    return Finalprobabilitymap

if __name__ == '__main__':
    img = cv2.imread("..\..\..\data\Paviau\paviaU(60,27,17).tif")

    height, width, channel = img.shape[:3]
    featuremap = np.zeros(img.shape, np.float)
    for i in range(height):
        for j in range(width):
            Growseed = Areagrow([[i, j]], img)
            featuremap[i, j, :] = Growseed
    print(featuremap.shape)
    print(featuremap)


    path = '..\..\..\data\TrainSample2\Paviau\paviau_50.txt'

    classnumber = 9
    M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6,M0directgroup7, M0directgroup8, M0directgroup9 = Get_intrinal_sample(path, classnumber)
    T2 = [3, 4, 5, 6, 7, 8]
    for k in range(len(T2)):

        #后续可进行扩充
        Finalprobabilitymap = Svmgroungtruthmap(M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, M0directgroup7, M0directgroup8, M0directgroup9, img, classnumber, featuremap, T2[k])

        print(Finalprobabilitymap.shape)
        #投票
        Resultmap = np.zeros((img.shape[0], img.shape[1]), np.uint8)
        for i in range(Finalprobabilitymap.shape[0]):
            for j in range(Finalprobabilitymap.shape[1]):
                Array = []
                for band in range(Finalprobabilitymap.shape[2]):
                    Array.append(Finalprobabilitymap[i,j,band])
                    maxindex = Array.index(max(Array))
                    Resultmap[i,j] = maxindex+1
        print(Resultmap)
        cv2.imwrite('..\..\..\Experiment6_T1\Paviau\\SCI_Result_{}.bmp'.format(T2[k]), Resultmap)