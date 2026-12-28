from pathlib import Path
import cv2, numpy as np, string
from PIL import Image
from collections import defaultdict
import json
root=Path('data')
# page, baseline, relative scale, labelled horizontal intervals
labels="""1 343 1 Use:166:212 forward:231:348 prop:382:443 for:469:506 predicting:533:663 the:686:728 output:745:836
1 418 1 Choose:162:246 a:275:299 loss:318:369 function:382:491 let:522:558
1 495 1 Calculate:164:280 the:298:339 loss:362:409 and:435:493 try:531:584 to:598:631 minimize:654:776 it:790:828 by:857:896 adjusting:921:1047
1 533 1 weights:160:263 bias:336:402 using:432:504
1 923 1 only:185:249 can:315:370 be:401:435 changed:460:577 can:713:765 be:781:813 changed:825:943
1 1123 1 where:270:343
2 135 1 used:153:212 to:229:261 identify:288:390
2 144 1 degree:401:476 of:484:520 redundancy:528:686
2 545 1 Different:108:211 NF:231:284 are:300:351 redundancy:386:535
2 550 1 as:580:615 we:626:666 go:675:712 down:728:809
2 945 1 To:103:136 remove:150:270 redundancies:296:503 in:533:569 decompose:692:833
2 994 1 follows:211:327 BCNF:372:456
3 326 1.15 is:261:290 default:311:422 RDBMS:446:576 condition:592:732
3 544 1.15 Relation:159:308 is:409:439 in:464:505 no:713:757
3 589 1.15 attributes:157:311 are:347:408 present:438:550
3 634 1.15 Every:152:237 attribute:267:406 of:450:486 R:506:538 must:563:644 be:673:715 atomic:749:855
3 678 1.15 single:155:263 valued:303:399
3 720 1.15 Default:154:278 NF:317:373 of:391:425 RDBMS:436:550 relations:581:731 relation:836:957
3 764 1.15 is:200:231 by:278:326 default:350:460 by:596:643 RDBMS:669:786 guidelines:801:959
4 327 .94 CK:228:271 are:287:339 AB:389:425 AD:434:478 AC:494:535
4 372 .94 and:226:290 prime:340:420 attributes:449:569 are:602:652
4 488 .94 and:304:361 are:469:516 then:818:892
4 528 .94 what:210:294 are:318:369 its:401:447
4 795 .94 check:361:430 all:454:499 the:511:555 possible:562:659 subset:684:770
5 60 1.3 for:284:355 small:385:499
5 90 1.3 flat:645:727 file:748:812 system:842:962
5 109 1.3 can:980:1047 be:1071:1105 used:1128:1210
5 414 1.3 will:346:422 use:458:516 set:565:631
5 426 1.3 theory:674:805 to:846:895
5 439 1.3 calculate:911:1070 the:1128:1199
5 455 1.3 number:226:390
5 875 1.3 x:509:539 y:567:593
6 455 1.35 apply:237:342 kernel:374:502
6 605 1.35 linearly:107:218 separable:231:396
6 851 1.35 RBF:155:269 Radial:372:510 Basis:540:650
1 342 1 .:836:849
1 261 1 1:409:430 0:516:543
2 624 1 2:329:358
2 663 1 3:329:358
2 741 1 4:331:364
6 858 1.35 function:686:858"""
labels+="\n"+Path("extra.txt").read_text().strip()
alphabet=string.ascii_letters
def train():
    pages=[]
    for page in range(1,1+max(int(row.split()[0]) for row in labels.splitlines())):
        path=root / f'page-{page}.png'
        im=cv2.imread(str(path),0)
        diff=cv2.subtract(cv2.GaussianBlur(im,(0,0),4),im)
        line=cv2.morphologyEx(diff,cv2.MORPH_OPEN,np.ones((1,32),np.uint8))
        pages.append(cv2.subtract(diff,line))
    words=[]
    for row in labels.splitlines():
        i,y,k,*boxes=row.split()
        y=int(y); k=float(k)
        for box in boxes:
            w,l,r=box.split(':')
            a=pages[int(i)-1][y-round(30*k):y+round(19*k),int(l):int(r)]
            a=cv2.resize(a,(round(a.shape[1]/k),49),interpolation=cv2.INTER_AREA)
            a=np.clip((a.astype(float)-12)*300/max(15,np.percentile(a,99)-12),0,255).astype('uint8')
            cols=np.where(a.sum(0)>230)[0]
            words.append((w,a[:,cols[0]:cols[-1]+1]))
    X=np.array([[w.count(c) for c in alphabet] for w,a in words])
    Y=np.array([a.shape[1] for w,a in words])
    prior=np.array([6 if c in 'iltfj' else 17 if c in 'mw' or c.isupper() else 12 for c in alphabet])
    def fit(x,y):
        return np.linalg.solve(x.T@x+4*np.eye(len(prior)),x.T@y+4*prior)
    test=np.arange(len(Y))%5==0
    print(len(Y),'validation width MAE',np.abs(X[test]@fit(X[~test],Y[~test])-Y[test]).mean())
    widths=dict(zip(alphabet,fit(X,Y)))
    bank=defaultdict(list)
    aligned=[]
    for w,a in words:
        bank[w].append(a)
        if len(w)==1:continue
        target=np.array([widths[c] for c in w])
        target*=a.shape[1]/target.sum()
        costs={0:(0,[])}
        for j,t in enumerate(target):
            end=sum(target[:j+1])
            nxt={}
            for b in ([a.shape[1]] if j==len(w)-1 else range(max(2,round(end)-6),min(a.shape[1],round(end)+7))):
                penalty=0 if b==a.shape[1] else a[:,b-1:b+1].sum()/510
                options=[(v+((b-u-t)/3)**2+penalty,path+[b]) for u,(v,path) in costs.items() if b-u>=2]
                if options:nxt[b]=min(options)
            costs=nxt
        if costs:
            u=0
            cuts=[]
            for c,b in zip(w,costs[a.shape[1]][1]):
                g=a[:,u:b];u=b
                cuts.append(g)
                if g.sum()>2500:bank[c].append(g)
            aligned.append((w,cuts))
    np.savez_compressed("aligned.npz",**{f"{i}_{w}_{j}":g for i,(w,cuts) in enumerate(aligned) for j,g in enumerate(cuts)})
    print("words",len(words))
    print('missing' ,set(alphabet)-bank.keys())
    np.savez_compressed('natural.npz',**{w+"_"+str(j):a for w,gs in bank.items() for j,a in enumerate(gs)},widths=list(widths.values()))
if __name__=='__main__':train()
