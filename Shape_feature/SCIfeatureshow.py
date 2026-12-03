#生成SCI特征图，先看看效果，好的话再集成

import cv2
import numpy as np
import math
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
            if (not visited[cur_x][cur_y]) and math.fabs(int(grayimg[cur_x][cur_y]) - int(grayimg[x][y])) <= 3:
                visited[cur_x][cur_y] = 1
                Seed.append([cur_x, cur_y])
                resultseed.append([cur_x,cur_y])
                count = count+1
        if count>32000:
             break





    # visited1 = np.zeros(grayimg.shape, np.uint8)
    # for i in range(visited.shape[0]):
    #     for j in range(visited.shape[1]):
    #         if visited[i,j]==1:
    #             visited1[i,j]=255
    # cv2.imshow("visited", visited1)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    Size_k = len(resultseed)
    K_x = []
    K_y = []
    for i in range(len(resultseed)):
        K_x.append(resultseed[i][0])
        K_y.append(resultseed[i][1])
    V_x = np.var(K_x)
    V_y = np.var(K_y)
    SCI = (Size_k**0.8)/(1+(V_y+V_x)**0.8)
    return SCI


    # return resultseed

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

    img = cv2.imread("..\..\..\data\Scale32\Scale32.bmp")

    height, width, channel = img.shape[:3]
    Staticfeaturemap = np.zeros((img.shape[0],img.shape[1]), np.float)


    for i in range(height):
        for j in range(width):
            staticfeature = Areagrow([[i, j]], img)#获取每个坐标增长区域样本
            #统计区域增长均值特征

            Staticfeaturemap[i, j] = staticfeature
            #Ratio形状特征
    max_array = []
    for i in range(len(Staticfeaturemap)):
        max_array.append(max(Staticfeaturemap[i]))
    max = max(max_array)
    for i in range(Staticfeaturemap.shape[0]):
        for j in range(Staticfeaturemap.shape[1]):
            Staticfeaturemap[i, j] = (Staticfeaturemap[i,j]/max)*255


    cv2.imwrite("..\..\..\data\Scale32\SCI\\SCI_T1=3_T2=32000.bmp", Staticfeaturemap)
