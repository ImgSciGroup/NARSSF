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




img = cv2.imread("..\data\paviaU\paviaU(60,27,17).tif")
height, width, channel = img.shape[:3]
featuremap = np.zeros(img.shape, np.float)
for i in range(height):
    for j in range(width):
        Growseed=Areagrow([[i,j]], img)
        featuremap[i, j,:] = Growseed
print(featuremap.shape)
print(featuremap)





