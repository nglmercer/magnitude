import sys, wave
import numpy as np
from gguf import GGUFReader
from scipy.special import erf
from scipy.io import wavfile

mmproj,wavpath,outpath=sys.argv[1:4]
reader=GGUFReader(mmproj)
tensors={t.name:t for t in reader.tensors}

def dequant(t):
    x=t.data
    if x.dtype==np.float32: return np.asarray(x)
    if x.dtype==np.float16: return np.asarray(x,dtype=np.float32)
    if x.dtype!=np.uint8: raise Exception((t.name,x.dtype))
    # q8_0 rows: blocks of fp16 scale + 32 int8 values
    rows=x.shape[0]; rowbytes=x.shape[1]; blocks=rowbytes//34
    y=x.reshape(rows,blocks,34)
    scale=y[:,:,:2].copy().view('<f2').reshape(rows,blocks,1).astype(np.float32)
    q=y[:,:,2:].view(np.int8).astype(np.float32)
    out=(scale*q).reshape(rows,blocks*32)
    logical=t.shape[::-1] if False else None
    return out

def T(name):
    return dequant(tensors[name])

def ln(x,w,b,eps=1e-5):
    mean=x.mean(axis=-1,keepdims=True)
    var=((x-mean)**2).mean(axis=-1,keepdims=True)
    return (x-mean)/np.sqrt(var+eps)*w+b

def gelu(x): return 0.5*x*(1+erf(x/np.sqrt(2.0)))

def lin(x,w,b=None):
    y=x@w.T
    if b is not None: y+=b
    return y

def preprocess(path):
    rate,pcm=wavfile.read(path)
    if pcm.dtype!=np.int16 or rate!=16000: raise Exception((rate,pcm.dtype))
    if pcm.ndim==2: pcm=pcm.mean(axis=1)
    samples=pcm.astype(np.float32)/32768.0
    n_fft=400; hop=160; mel_bins=128; bins=n_fft//2+1; pad=n_fft//2
    frames=max(len(samples)//hop,1)
    padded=np.pad(samples,pad,mode='reflect') if len(samples)>1 else np.pad(samples,pad)
    n=np.arange(n_fft,dtype=np.float32)
    window=0.5-0.5*np.cos(2*np.pi*n/n_fft)
    freqs=np.arange(bins,dtype=np.float32)*rate/n_fft
    def hz_to_mel(hz):
        return np.where(hz<1000,hz*3/200,15+np.log(hz/1000)/(np.log(6.4)/27))
    def mel_to_hz(mel):
        return np.where(mel<15,mel*200/3,1000*np.exp((mel-15)*np.log(6.4)/27))
    low=hz_to_mel(0.); high=hz_to_mel(rate/2.)
    pts=mel_to_hz(low+(high-low)*np.arange(mel_bins+2)/(mel_bins+1))
    filters=np.zeros((mel_bins,bins),dtype=np.float32)
    for m in range(mel_bins):
        left,center,right=pts[m:m+3]
        enorm=2/max(right-left,1e-30)
        rising=(freqs-left)/max(center-left,1e-30)
        falling=(right-freqs)/max(right-center,1e-30)
        filters[m]=np.maximum(0,np.minimum(rising,falling))*enorm
    # vectorized direct DFT matching the Rust f32 contract closely enough for validation
    feats=np.zeros((mel_bins,frames),dtype=np.float32)
    for fi in range(frames):
        frame=padded[fi*hop:fi*hop+n_fft]*window
        angles=-2*np.pi*np.outer(np.arange(bins),n)/n_fft
        real=np.sum(frame*np.cos(angles),axis=1)
        imag=np.sum(frame*np.sin(angles),axis=1)
        power=real*real+imag*imag
        feats[:,fi]=np.log10(np.maximum(filters@power,1e-10))
    floor=feats.max()-8
    feats=(np.maximum(feats,floor)+4)/4
    return feats.astype(np.float32)

def conv(x,w,b):
    # x [cin,h,w], w [cout,cin,3,3]
    cin,h,wd=x.shape; cout=w.shape[0]
    ow=(wd-1)//2+1; oh=(h-1)//2+1
    positions=ow*oh; kernel=cin*9
    cols=np.zeros((positions,kernel),dtype=np.float32)
    for oy in range(oh):
      for ox in range(ow):
        pos=oy*ow+ox
        for ic in range(cin):
          for ky in range(3):
            yy=oy*2+ky-1
            if yy<0 or yy>=h: continue
            for kx in range(3):
              xx=ox*2+kx-1
              if 0<=xx<wd:
                cols[pos,ic*9+ky*3+kx]=x[ic,yy,xx]
    y=cols@w.reshape(cout,-1).T+b.reshape(-1)
    z=np.zeros((cout,oh,ow),dtype=np.float32)
    for pos in range(positions):
      oy=pos//ow; ox=pos%ow
      z[:,oy,ox]=gelu(y[pos])
    return z

def encode(features):
    mel,frames=features.shape
    chunks=(frames+99)//100
    allrows=[]
    for c in range(chunks):
      valid=min(100,frames-c*100)
      cur=np.zeros((1,mel,100),dtype=np.float32)
      cur[0,:,:valid]=features[:,c*100:c*100+valid]
      for i in (1,2,3):
        cur=conv(cur,T(f'a.conv2d.{i}.weight'),T(f'a.conv2d.{i}.bias'))
      cout,h,w=cur.shape
      # rows w, flattened feature h + 16*c
      cols=np.zeros((w,cout*h),dtype=np.float32)
      for row in range(w):
       for oc in range(cout):
        for hh in range(h): cols[row,hh+h*oc]=cur[oc,hh,row]
      y=lin(cols,T('a.conv_out.weight'),None)
      pos=T('a.position_embd.weight')[:w]
      allrows.append(y+pos)
    def rows_for(n):
      full=n//100; tail=n%100
      conv1=lambda x:(x-1)//2+1
      conv3=lambda x:conv1(conv1(conv1(x)))
      return full*conv3(100)+(conv3(tail) if tail else 0)
    valid_rows=rows_for(frames)
    x=np.concatenate(allrows,axis=0)[:valid_rows]
    # attention windows, 104 rows per 800 input frames
    winrows=rows_for(800)
    bounds=[]; rem=valid_rows
    while rem:
      z=min(winrows,rem); bounds.append(z); rem-=z
    for blk in range(18):
      p=f'a.blk.{blk}.'
      nx=ln(x,T(p+'ln1.weight'),T(p+'ln1.bias'))
      q=lin(nx,T(p+'attn_q.weight'),T(p+'attn_q.bias'))
      k=lin(nx,T(p+'attn_k.weight'),T(p+'attn_k.bias'))
      v=lin(nx,T(p+'attn_v.weight'),T(p+'attn_v.bias'))
      heads=14; hd=64; hidden=896; scale=hd**-0.5
      mixed=np.zeros_like(x)
      first=0
      for window in bounds:
        end=first+window
        for head in range(heads):
          sl=np.s_[first:end,head*hd:(head+1)*hd]
          qh=q[sl]; kh=k[sl]; vh=v[sl]
          scores=(qh@kh.T)*scale
          scores-=scores.max(axis=1,keepdims=True)
          probs=np.exp(scores); probs/=probs.sum(axis=1,keepdims=True)
          mixed[sl]=probs@vh
        first=end
      x=x+lin(mixed,T(p+'attn_out.weight'),T(p+'attn_out.bias'))
      nx=ln(x,T(p+'ln2.weight'),T(p+'ln2.bias'))
      ff=gelu(lin(nx,T(p+'ffn_up.weight'),T(p+'ffn_up.bias')))
      x=x+lin(ff,T(p+'ffn_down.weight'),T(p+'ffn_down.bias'))
    x=ln(x,T('a.post_ln.weight'),T('a.post_ln.bias'))
    x=gelu(lin(x,T('mm.a.mlp.1.weight'),T('mm.a.mlp.1.bias')))
    x=lin(x,T('mm.a.mlp.2.weight'),T('mm.a.mlp.2.bias'))
    return x.astype(np.float32)

import os
if os.environ.get('FEATURE_BIN'):
    features=np.fromfile(os.environ['FEATURE_BIN'],dtype='<f4').reshape(128,-1).copy()
else:
    features=preprocess(wavpath)
print('features' ,features.shape,features.dtype,features.mean(),np.sqrt((features**2).mean()),flush=True)
out=encode(features)
print('output',out.shape,out.dtype,out.mean(),np.sqrt((out**2).mean()),flush=True)
print('first',out.reshape(-1)[:8].tolist(),flush=True)
print('last',out.reshape(-1)[-8:].tolist(),flush=True)
np.save(outpath,out)
