#生成增长区域Ratio特征图，先看看效果，好的话再集成

import cv2
import numpy as np
import math
def Areagrow(Seed, Originalimg):#每类上一次增加的全部种子

    resultseed = []
    grayimg = cv2.cvtColor(Originalimg, cv2.COLOR_BGR2GRAY)
    directs = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
    visited = np.zeros(grayimg.shape, np.uint8)
    resultseed.append(Seed[0])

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




    # visited1 = np.zeros(grayimg.shape, np.uint8)
    # for i in range(visited.shape[0]):
    #     for j in range(visited.shape[1]):
    #         if visited[i,j]==1:
    #             visited1[i,j]=255
    # cv2.imshow("visited", visited1)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()


    return resultseed

def Shapefeature_ratio(Originalimg, Areagrowseed, Centerseed):
    Linenumber = 8
    L1, L2, L3, L4, L5, L6, L7, L8 = [0 for n in range(Linenumber)]  # 放坐标[x,y]
    # direct = [0, 45, 90, 135, 180, 225, 270, 315, 360]
    for i in range(Linenumber):
        x, y = Centerseed[0], Centerseed[1]
        if i == 0:
            for n in range(y, Originalimg.shape[1]):
                if [x, n] in Areagrowseed:
                    L1 += 1
        if i == 1:
            for n in range(0, Originalimg.shape[1]):
                if ([x-n, y+n] in Areagrowseed) and x-n >= 0 and y+n < Originalimg.shape[1]:
                    L2 += 1
        if i == 2:
            for m in range(0, x+1):
                if [x-m, y] in Areagrowseed:
                    L3 += 1
        if i == 3:
            for n in range(0, y+1):
                if ([x-n, y-n] in Areagrowseed) and x-n >= 0 and y+n >= 0:
                    L4 += 1
        if i == 4:
            for n in range(0, y+1):
                if [x, y-n] in Areagrowseed:
                    L5 += 1
        if i == 5:
            for n in range(0, Originalimg.shape[1]):
                if ([x + n, y - n] in Areagrowseed) and x + n < Originalimg.shape[1] and y - n >= 0:
                    L6 += 1

        if i == 6:
            for m in range(x, Originalimg.shape[0]):
                if [m, y] in Areagrowseed:
                    L7 += 1

        if i == 7:
            for n in range(0, img.shape[1]):
                if ([x+n, y+n] in Areagrowseed) and x+n < Originalimg.shape[0] and y+n < Originalimg.shape[1]:
                    L8 += 1
    Line = []
    for i in range(Linenumber):
        Line.append(locals()['L{0}'.format(i+1)])
    Line = sorted(Line)
    Ratio = math.atan((Line[0]+Line[1]+Line[2]+Line[3])/(Line[5]+Line[6]+Line[7]+Line[4]))
    return Ratio




if __name__ == '__main__':

    img = cv2.imread("..\..\..\data\Scale32\Scale32.bmp")

    height, width, channel = img.shape[:3]
    Ratiofeaturemap = np.zeros((img.shape[0],img.shape[1]), np.float)

    for i in range(height):
        for j in range(width):
            Growseed = Areagrow([[i, j]], img)#获取每个坐标增长区域样本
            #统计区域增长均值特征
            Ratio_feature = Shapefeature_ratio(img, Growseed, [i,j])
            Ratiofeaturemap[i, j] = Ratio_feature
            #Ratio形状特征
    max_array = []
    for i in range(len(Ratiofeaturemap)):
        max_array.append(max(Ratiofeaturemap[i]))
    max = max(max_array)
    for i in range(Ratiofeaturemap.shape[0]):
        for j in range(Ratiofeaturemap.shape[1]):
            Ratiofeaturemap[i, j] = (Ratiofeaturemap[i,j]/max)*255


    cv2.imwrite("..\..\..\data\Scale32\Ratio\Ratio.bmp", Ratiofeaturemap)