"""Recherche des radiographies présentes deux fois. Trace du travail fait avant le protocole ; le résultat est dans donnees_csxa/doublons.csv.

Entrées : points.csv (une ligne par image), mini.npy (images en 32 x 40), archive PNG. Candidats : miniatures corrélées à plus de 0,92 parmi les 4 plus
proches voisins, ou à plus de 0,98. Puis corrélation des détails en 512 x 416 après recalage par translation ; seuil retenu : 0,5.
"""
import zipfile,io,numpy as np,pandas as pd,cv2
from PIL import Image
r=pd.read_csv('points.csv',dtype={'image':str});Z=np.load('mini.npy').reshape(len(r),-1);Z=(Z-Z.mean(1,keepdims=True))/(Z.std(1,keepdims=True)+1e-6)/np.sqrt(Z.shape[1]);C=Z@Z.T;np.fill_diagonal(C,-1);V=np.argsort(-C,1)[:,:4];K={(min(i,j),max(i,j)) for i in range(len(C)) for j in V[i] if C[i,j]>.92}|set(zip(*np.where(np.triu(C,1)>.98)));I,J=np.array(sorted(K)).T;print(len(I),'paires candidates')
P=zipfile.ZipFile('brut/datasets-PNG.zip');M={}
def g(i):
    if i not in M: M[i]=cv2.resize(np.asarray(Image.open(io.BytesIO(P.read(f'datasets-PNG/{r.image[i]}.png'))).convert('L')),(416,512),interpolation=cv2.INTER_AREA).astype(np.float32)
    return M[i]
def hp(a): b=a-cv2.GaussianBlur(a,(0,0),4);b=b[20:-20,20:-20];return (b-b.mean())/(b.std()+1e-6)
H={}
def h(i):
    if i not in H:
        H[i]=hp(g(i)); M.pop(i)
    return H[i]
o=[]
for a,b in zip(I,J):
    t=h(a)[30:-30,30:-30];m=cv2.matchTemplate(h(b),((t-t.mean())/t.std()).astype(np.float32),cv2.TM_CCOEFF_NORMED).max();o.append((r.image[a],r.image[b],float(C[a,b]),float(m),r.largeur[a],r.largeur[b],r.hauteur[a],r.hauteur[b],r.cobb_source[a],r.cobb_source[b],r.groupe[a],r.groupe[b]))
d=pd.DataFrame(o,columns='a b bas detail wa wb ha hb ca cb ga gb'.split());d.to_csv('paires.csv',index=False);print(np.histogram(d.detail,bins=np.r_[-1,np.arange(.05,1.05,.05)]));print(d[(d.detail>.2)&(d.detail<.62)].round(3).to_string())
