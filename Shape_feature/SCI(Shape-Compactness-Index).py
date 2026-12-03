import cv2
import numpy as np
import math
import linecache

def StaticAreagrow(Seed, Originalimg):#增长区域均值统计信息不同于其他形状信息，可以现象如果规定区域大小，在大范围地物增长的区域几乎一样，形状是在人为，所以去掉size约束自动增长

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


    return resultseed

def ShapeAreagrow(Seed, Originalimg):#增长区域均值统计信息不同于其他形状信息，可以现象如果规定区域大小，在大范围地物增长的区域几乎一样，形状是在人为，所以去掉size约束自动增长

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

    # visited1 = np.zeros(grayimg.shape, np.uint8)
    # for i in range(visited.shape[0]):
    #     for j in range(visited.shape[1]):
    #         if visited[i,j]==1:
    #             visited1[i,j]=255
    # cv2.imshow("visited", visited1)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()


    return resultseed

def Claffifier():


def Get_intrinal_sample(Path, Classnumber):
    M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6 = [[] for x in range(Classnumber)]  # 放坐标[x,y]

    trainsample = []
    traintxt = open(Path, 'r')
    txtnumber = len(traintxt.readline())
    with open(Path, 'r') as train:
        for j in range(1, len(open(Path).readlines()) + 1):
            lindata = linecache.getline(Path, j)
            data_label, data_x, data_y = int(lindata.split(',')[0]), int(lindata.split(',')[1]), int(lindata.split(',')[2])
            locals()['M0directgroup{0}'.format(data_label)].append([data_x, data_y])
    return M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6


def Staticfeature(Originalimg, Areagrowseed):#求统计信息
    seedfeature1 = []
    seedfeature2 = []
    seedfeature3 = []
    for i in range(len(Areagrowseed)):
        x, y = Areagrowseed[i][0], Areagrowseed[i][1]
        seedfeature1.append(Originalimg[x, y, 0])
        seedfeature2.append(Originalimg[x, y, 1])
        seedfeature3.append(Originalimg[x, y, 2])
    Areagrow_average_feature = [round(sum(seedfeature1) / len(seedfeature1), 2),
                                round(sum(seedfeature2) / len(seedfeature2), 2),
                                round(sum(seedfeature3) / len(seedfeature3), 2)]


    return Areagrow_average_feature




def Shapefeature_Ratio(Originalimg, Areagrowseed):



def Shapefeature_var():

def Shapefeature_sci(Originalimg, Areagrowseed):
    #w = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]#W权重列表
    Size_k = len(Areagrowseed)
    K_x = []
    K_y = []
    for i in range(len(Areagrowseed)):
        K_x.append(Areagrowseed[i][0])
        K_y.append(Areagrowseed[i][1])
    V_x = np.var(K_x)
    V_y = np.var(K_y)
    SCI = (Size_k**0.8)/(1+(V_y+V_x)**0.8)
    return SCI




def Fusion():



if __name__ == '__main__':

    img = cv2.imread("..\..\..\data\Scale32\Scale32.bmp")

    height, width, channel = img.shape[:3]
    Staticfeaturemap = np.zeros(img.shape, np.float)

    for i in range(height):
        for j in range(width):
            Growseed = StaticAreagrow([[i, j]], img)#获取每个坐标增长区域样本
            #统计区域增长均值特征
            staticfeature = Staticfeature(img, Growseed)
            Staticfeaturemap[i, j, :] = staticfeature
            #Ratio形状特征





    path = '..\..\..\data\TrainSample2\Scale32.txt'

    classnumber = 6
    M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6 = Get_intrinal_sample(path, classnumber)
    #后续可进行扩充
    Finalprobabilitymap = Svmgroungtruthmap(M0directgroup1, M0directgroup2, M0directgroup3, M0directgroup4, M0directgroup5, M0directgroup6, img, classnumber, featuremap)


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
    cv2.imwrite('..\..\..\Experiment1_Ourmethod\Scale32\PSI\TraditionPSI_Result.bmp', Resultmap)

