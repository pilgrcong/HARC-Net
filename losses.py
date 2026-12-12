"""Raw-output reconstruction objectives; validation metrics use a separate protocol."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def ssim_per_image(prediction,target,window_size=11,sigma=1.5):
    """Current DEA local Gaussian valid-convolution SSIM, without input clipping.

    The Gaussian and covariance formula are differentiable through raw RGB;
    default data_range=1, K1=.01, K2=.03. Only tiny inputs shrink the odd window.
    """
    if prediction.shape!=target.shape or prediction.ndim!=4:
        raise ValueError('SSIM expects matching NCHW tensors')
    window=min(window_size,prediction.shape[-2],prediction.shape[-1]);window-=1-window%2
    if window<1:raise ValueError('Empty image')
    coordinates=torch.arange(window,dtype=prediction.dtype,device=prediction.device)-(window-1)/2
    gaussian=torch.exp(-coordinates.square()/(2*sigma*sigma));gaussian=gaussian/gaussian.sum()
    kernel=(gaussian[:,None]*gaussian[None,:]).expand(prediction.shape[1],1,window,window)
    conv=lambda image:F.conv2d(image,kernel,groups=prediction.shape[1])
    ux,uy=conv(prediction),conv(target)
    vx,vy=conv(prediction.square())-ux.square(),conv(target.square())-uy.square()
    covariance=conv(prediction*target)-ux*uy
    c1,c2=.01**2,.03**2
    score=((2*ux*uy+c1)*(2*covariance+c2))/((ux.square()+uy.square()+c1)*(vx+vy+c2))
    return score.mean((1,2,3))


class L1SSIMLoss(nn.Module):
    def __init__(self,l1=1.0,ssim=.2):
        super().__init__();self.l1,self.ssim=float(l1),float(ssim)
        if not all(math.isfinite(x) and x>=0 for x in (self.l1,self.ssim)) or self.l1+self.ssim<=0:
            raise ValueError('Finite nonnegative weights with at least one positive are required')
        self.last_l1=self.last_ssim=self.last_total=None
        self.loss_formula=f'{self.l1:g} * L1 + {self.ssim:g} * (1 - SSIM)'

    def forward(self,prediction,target,_input=None):
        l1=F.l1_loss(prediction,target);structural=1-ssim_per_image(prediction,target).mean()
        loss=self.l1*l1+self.ssim*structural
        self.last_l1,self.last_ssim,self.last_total=l1.detach(),structural.detach(),loss.detach()
        return loss

    def components(self):
        if self.last_total is None:return {}
        return {'l1':self.last_l1,'ssim':self.last_ssim,'weighted_l1':self.l1*self.last_l1,'weighted_ssim':self.ssim*self.last_ssim,'total':self.last_total}


class OuterMSELoss(nn.Module):
    def __init__(self,weight=1.0):
        super().__init__();self.weight=float(weight)
        if not math.isfinite(self.weight) or self.weight<=0:raise ValueError('MSE weight must be finite and positive')
        self.last_mse=self.last_total=None
        self.outer_loss_formula=f'{self.weight:g} * MSE (raw RGB; mean over batch, channels and pixels)'
        self.loss_formula=self.outer_loss_formula

    def forward(self,prediction,target,_input=None):
        if prediction.shape!=target.shape:raise ValueError('MSE expects matching shapes')
        mse=F.mse_loss(prediction,target);loss=self.weight*mse
        self.last_mse,self.last_total=mse.detach(),loss.detach();return loss

    def components(self):
        if self.last_total is None:return {}
        return {'mse':self.last_mse,'weighted_mse':self.weight*self.last_mse,'total':self.last_total}
