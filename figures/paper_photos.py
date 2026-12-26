"""从本地论文 PDF 读取嵌入的缩略照片。只取指定的像素数组。"""
import csv
import hashlib
import numpy as np
import pymupdf

def read(data, source):
    with (data/'photo_boxes.csv').open(encoding='utf-8',newline='')as fp:
        boxes=list(csv.DictReader(fp))
    if len(boxes)!=17 or len({item['index']for item in boxes})!=8:
        raise ValueError('Expected 17 placements of 8 photographs')
    dims={(int(b['width_px']),int(b['height_px']))for b in boxes}
    allowed={b['rgb_sha256']for b in boxes}
    images={}
    # 不使用页面截图，不读取文字或矢量路径，忽略所有其他图像。
    with pymupdf.open(source)as doc:
        if not doc.is_pdf or doc.needs_pass:
            raise ValueError('Supply the local paper PDF from the course package.')
        for page in doc:
            for xref,alpha,w,h,*_ in page.get_images(full=True):
                if (w,h)not in dims:
                    continue
                rgb=pymupdf.Pixmap(doc,xref)
                if rgb.n!=3 or rgb.alpha:
                    continue
                stream=rgb.samples
                digest=hashlib.sha256(stream).hexdigest()
                if digest not in allowed:
                    continue
                x=np.frombuffer(stream,dtype=np.uint8).reshape((h,w,3))
                mask_digest=''
                if alpha:
                    mask=pymupdf.Pixmap(doc,alpha)
                    if (mask.width,mask.height,mask.n)!=(w,h,1):
                        raise ValueError('Unexpected photo mask dimensions')
                    mask_digest=hashlib.sha256(mask.samples).hexdigest()
                    x=np.dstack((x,np.frombuffer(mask.samples,dtype=np.uint8).reshape((h,w))))
                images[digest,mask_digest]=x
    result={}
    for r in boxes:
        key=(r['rgb_sha256'],r['alpha_sha256'])
        if key not in images:
            raise ValueError('Photographs differ. Use the unmodified local PDF or the original CIFAR-10 archive.')
        a=images[key]
        if a.shape[:2]!=(int(r['height_px']),int(r['width_px'])):
            raise ValueError('Photograph shape changed')
        result[(r['figure'],int(r['index']),round(float(r['x']),1),round(float(r['y']),1))]=(a,float(r['dx']),float(r['dy']))
    return {'placements':result}

def place(samples,ax,fig,index,x,y,zorder):
    # 论文以 100 dpi 储存照片。每个像素占 0.72 pt，亚像素对齐量见 CSV。
    img,dx,dy=samples['placements'][fig,int(index),round(x,1),round(y,1)]
    h,w=img.shape[:2]
    left=x+dx
    top=y+dy
    ax.imshow(img,extent=(left,left+.72*w,top+.72*h,top),aspect='auto',origin='upper',interpolation='none',zorder=zorder)
