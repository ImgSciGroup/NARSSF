#生成SCI特征图，先看看效果，好的话再集成

import cv2
import numpy as np
import math
def Areagrow(Seed, Originalimg, T1, T2):#每类上一次增加的全部种子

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
            if (not visited[cur_x][cur_y]) and math.fabs(int(grayimg[cur_x][cur_y]) - int(grayimg[x][y])) <= T1:
                visited[cur_x][cur_y] = 1
                Seed.append([cur_x, cur_y])
                resultseed.append([cur_x,cur_y])
                count = count+1
            if count>T2:

                break

    Size_k = len(resultseed)
    K_x = []
    K_y = []
    for i in range(len(resultseed)):
        K_x.append(resultseed[i][0])
        K_y.append(resultseed[i][1])
    V_x = np.var(K_x)
    V_y = np.var(K_y)
    SCI = (Size_k ** 0.8) / (1 + (V_y + V_x) ** 0.8)





    # visited1 = np.zeros(grayimg.shape, np.uint8)
    # for i in range(visited.shape[0]):
    #     for j in range(visited.shape[1]):
    #         if visited[i,j]==1:
    #             visited1[i,j]=255
    # cv2.imshow("visited", visited1)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()


    return SCI

# def Shapefeature_sci(Originalimg, Areagrowseed):
#     #w = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]#W权重列表
#     Size_k = len(Areagrowseed)
#     K_x = []
#     K_y = []
#     for i in range(len(Areagrowseed)):
#         K_x.append(Areagrowseed[i][0])
#         K_y.append(Areagrowseed[i][1])
#     V_x = np.var(K_x)
#     V_y = np.var(K_y)
#     SCI = (Size_k**0.8)/(1+(V_y+V_x)**0.8)
#     return SCI

if __name__ == '__main__':

    img = cv2.imread("..\..\..\data\dataset\ZH3\zh3.tif")
    T1 = [5]

    T2 = [30000]
    for i in range(len(T1)):
        for j in range(len(T2)):
            height, width, channel = img.shape[:3]
            Staticfeaturemap = np.zeros((img.shape[0],img.shape[1]), np.float)

            for m in range(height):
                for n in range(width):
                    Staticfeaturemap[m, n] = Areagrow([[m, n]], img, T1[i], T2[j])#获取每个坐标增长区域样本

            max_array = []
            for m in range(len(Staticfeaturemap)):
                max_array.append(max(Staticfeaturemap[m]))
            maxnum = max(max_array)
            for m in range(Staticfeaturemap.shape[0]):
                for n in range(Staticfeaturemap.shape[1]):
                    Staticfeaturemap[m, n] = (Staticfeaturemap[m,n]/maxnum)*255


            cv2.imwrite("..\..\..\data\dataset\ZH3\SCI\SCI_T1={}_T2={}.bmp".format(T1[i], T2[j]), Staticfeaturemap)
