import cv2,numpy as np,string
from train import root
def isolated():
    im=cv2.imread(str(root / 'alphabet.png'),0)
    d=cv2.subtract(cv2.GaussianBlur(im,(0,0),5),im)
    d=cv2.subtract(d,cv2.morphologyEx(d,cv2.MORPH_OPEN,np.ones((1,46),np.uint8)))
    chars=string.ascii_letters+"1234567890.,!?-:;()'\"+=/%&@#"
    base=[121,165,215,260,312,353,390,449,497,540,592,638,683,731,780,820,872,928,974,1025,1073,1122,1170,1220,1263,1323]+[116,165,204,252,302,355,405,448,495,549,592,639,684,736,779,834,882,929,982,1026,1073,1118,1174,1224,1272,1322]+[113,156,207,257,300,352,394,450,492,594,634,682,745,794,835,875,922,982,1030,1067,1123,1173,1218,1274,1323,1370,1427,1474]
    for i,(c,b) in enumerate(zip(chars,base,strict=True)):
        x=[225,407,570][min(2,i//26)]
        l,r=x-34,x+34
        top,bot=b-40,b+5
        if c in 'aceimnosuvwxz':top=b-33
        if c in 'fgjypq':bot=b+22
        if c=='f':r=237;bot=387
        if c=='g':l=237;top=370;bot=437
        if c=='h':r=238;top=411
        if c=='j':r=227;top=504;bot=576
        if c=='k':l=225
        if c=='y':bot=1293
        if c=='Q':bot=894
        if c==',':bot=705
        if c=='@':top=1382;bot=1434
        if c=="'":top=1036
        if c=='-':top=812
        if c=='s':bot=988
        if c=='p':top=795;bot=845
        if c=='q':top=849
        if c=='r':top=895
        if c=='t':top=991
        if c=='Y':top=1236
        if c=="C":top=176
        if c=="R":top=895
        if c=="9":top=459
        if c==";":bot=937
        if c=="i":top=461
        if c=="f":l=215
        if c=="a":l=219
        a=np.clip((d[top:bot,l:r].astype(float)-14)*3.6,0,255).astype('uint8')
        n,ids,stats,_=cv2.connectedComponentsWithStats((a>35).astype('uint8'))
        for j in range(1,n):
            if stats[j,4]<7 or (stats[j,3]<=2 and c not in "=-"):a[ids==j]=0
        y,u=np.where(a>55)
        a=a[y.min():y.max()+1,u.min():u.max()+1]
        factor=.51 if c in 'acemnorsuvwxz' else .66
        h=min(44,round(a.shape[0]*factor))
        w=max(3,round(a.shape[1]*factor))
        start=min(49-h,max(0,30+round((top+y.min()-b)*factor)))
        g=np.zeros((49,w),np.uint8)
        g[start:start+h]=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)
        yield c,g
if __name__=='__main__':
    a=np.zeros((8*51,10*38),np.uint8)
    for i,(c,g) in enumerate(isolated()):
        y,x=i//10*51,i%10*38
        a[y:y+49,x:x+g.shape[1]]=g
    cv2.imwrite('glyphcheck.png',255-a)
