"""Author-verification checks of the review's published/standard analytical formulas.
Run: python benchmark.py
Outputs: CSV tables, summary.json, PDF/PNG figures. No external data.
"""
from pathlib import Path
import csv, json
import numpy as np
from scipy.special import exp1
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; FIG=ROOT/'figures'
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
mp.mp.dps=65
gamma=mp.euler
C_sharp=2*mp.log(mp.glaisher)+1
a=mp.mpf('1.5')
Z0 = 2*mp.zeta(-1,a)+mp.mpf(1)/4
Zprime = 4*mp.diff(lambda z: mp.zeta(z,a),-1)-mp.digamma(a)/2
Zprime += mp.fsum(2*mp.zeta(2*k-1,a)/(k*mp.mpf(4)**k) for k in range(2,65))
Wz=-Zprime/2
Wz_ind=mp.mpf(1)/4-2*mp.diff(mp.zeta,-1)
assert abs(Z0+mp.mpf(2)/3)<mp.mpf('1e-60')
assert abs(Wz-Wz_ind)<mp.mpf('1e-55')
C_heat=Wz+gamma*Z0/2
def sharp(L):
    n=mp.mpf(int(L))
    # exact identity: sum_{l=1}^L (2l+1) log[l(l+1)] / 2
    # log hyperfactorial = L log Gamma(L+1) - log Barnes G(L+1)
    w=2*(n*mp.loggamma(n+1)-mp.log(mp.barnesg(n+1)))+(n+mp.mpf('0.5'))*mp.log(n+1)
    power=n*n*mp.log(n)-n*n/2+2*n*mp.log(n)
    return w, w-power, power

def heat(X, q=0., include_constant=False, cutoff=50.):
    t=1/X**2
    L=int(np.ceil(np.sqrt(cutoff/t)))+5
    ls=np.arange(0 if include_constant else 1,L+1,dtype=float)
    lam=ls*(ls+1)+q; g=2*ls+1
    val=-.5*np.sum(g*exp1(t*lam))
    return val
def trace_log(X, q=0., cutoff=50.):
    t=1/X**2
    L=int(np.ceil(np.sqrt(cutoff/t)))+5
    l=np.arange(1,L+1,dtype=float); lam=l*(l+1)+q
    return .5*np.sum((2*l+1)*np.exp(-t*lam)*np.log(lam))

for X in [16.,512.,10000.]:
    assert np.isclose(heat(X,cutoff=50.),heat(X,cutoff=65.),rtol=1e-14,atol=1e-10)
    assert np.isclose(trace_log(X,cutoff=50.),trace_log(X,cutoff=65.),rtol=1e-14,atol=1e-10)

Ls=np.unique(np.rint(np.geomspace(2,10000,66)).astype(int))
rows=[]
for L in Ls:
    w,rem,p=sharp(L)
    Lm=mp.mpf(int(L))
    err=rem-mp.mpf(2)/3*mp.log(Lm)-C_sharp
    series=mp.mpf(31)/(360*Lm**2)-mp.mpf(1)/(12*Lm**3)+mp.mpf(47)/(630*Lm**4)
    X=float(L)
    vh=heat(X); rh=vh+X**2/2-(2/3)*np.log(X)
    vs=trace_log(X); rs=vs-X**2/2*(2*np.log(X)-float(gamma))
    rows.append([int(L),float(w),float(rem),float(err),float(series),vh,rh,vs,rs])
with (DATA/'spectral_benchmark.csv').open('w',newline='') as f:
    cw=csv.writer(f);cw.writerow(['L_or_X','sharp_raw','sharp_minus_power','sharp_finite_error','sharp_asymptotic_error','proper_time_raw','proper_time_finite','damped_log_raw','damped_log_finite']);cw.writerows(rows)

# Pairwise slopes after power subtraction, useful independently of constants.
qs=[0.,.5,2.]
Xs=[16,32,64,128,256,512]
srows=[]
for q in qs:
    for X in Xs:
        # compare massive deformation on same l>=1 subspace; direct sums
        def sr(L):
            l=np.arange(1,L+1,dtype=float)
            diff=.5*np.sum((2*l+1)*np.log1p(q/(l*(l+1))))
            return float(sharp(L)[1])+diff
        bs=(sr(2*X)-sr(X))/np.log(2)
        bh=(heat(2*X,q)+(2*X)**2/2-heat(X,q)-X**2/2)/np.log(2)
        srows.append([q,X,2/3+q,bs,bh])
with (DATA/'mass_deformation_slopes.csv').open('w',newline='') as f:
    cw=csv.writer(f);cw.writerow(['q_m2R2','X','theory_b','sharp_log_slope','proper_time_log_slope']);cw.writerows(srows)
assert max(abs(r[3]-r[2]) for r in srows if r[1]==512)<.004
assert max(abs(r[4]-r[2]) for r in srows if r[1]==512)<.001
# Independent brute force vs Barnes G; check sign and finite-L terms.
checks=[]
for L in [2,3,10,20,100]:
    direct=mp.fsum((2*l+1)*mp.log(l*(l+1))/2 for l in range(1,L+1))
    w,rem,_=sharp(L)
    assert abs(direct-w)<mp.mpf('1e-57')
    e=rem-mp.mpf(2)/3*mp.log(L)-C_sharp
    checks.append([L,float(abs(direct-w)),float(e)])
assert abs(rows[-1][6]-float(C_heat))<1e-5
assert abs(rows[-1][8]-float(Wz))<1e-5
# Scheme re-expansion: compare slopes in the actual shifted cutoff coordinates.
# Subtract all divergent terms except the pure logarithm.
def P(n): return n*(mp.log(n)-1)/2
def shifted_residual(L,a):
    Y=mp.mpf(L)+a
    w=sharp(L)[0]
    return w-(Y**2+(2-2*a)*Y)*mp.log(Y)+Y**2/2
def log_slope(f,L,coordinate):
    return (f(2*L)-f(L))/mp.log(coordinate(2*L)/coordinate(L))
scheme_rows=[]
for a0 in ['0','0.5','1']:
    a=mp.mpf(a0)
    pred=mp.mpf(2)/3+a*a-2*a
    for L in [100,1000,10000,100000]:
        bs=log_slope(lambda l: shifted_residual(l,a),L,lambda l: mp.mpf(l)+a)
        scheme_rows.append([f'L+{a0}',L,str(pred),str(bs),str(bs-pred)])
    assert abs(bs-pred)<mp.mpf('0.0001')
# Re-expressing p(L) exactly as p(Y-a) must leave residual slope unchanged.
for a in [mp.mpf('.5'),mp.mpf(1)]:
    v=log_slope(lambda l: sharp(l)[1],100000,lambda l: mp.mpf(l)+a)
    assert abs(v-mp.mpf(2)/3)<mp.mpf('0.00002')
for nu0 in ['0','0.2',str(mp.mpf(1)/3),'1','2']:
    nu=mp.mpf(nu0)
    coord=lambda l: mp.sqrt((mp.mpf(l)+1)**2-nu)
    residual=lambda l: sharp(l)[0]-P(coord(l)**2)
    pred=nu-mp.mpf(1)/3
    for L in [100,1000,10000,100000]:
        bs=log_slope(residual,L,coord)
        scheme_rows.append([f'sqrt((L+1)^2-{nu0})',L,str(pred),str(bs),str(bs-pred)])
    assert abs(bs-pred)<mp.mpf('0.00001')
    # Constant term after the logarithmic subtraction is 2 ln(A_G).
    assert abs(residual(100000)-pred*mp.log(coord(100000))-2*mp.log(mp.glaisher))<mp.mpf('1e-8')
with (DATA/'scheme_reexpansion.csv').open('w',newline='') as f:
    cw=csv.writer(f);cw.writerow(['cutoff_coordinate','L','analytic_b','evaluated_b','difference']);cw.writerows(scheme_rows)
# T(s) identity check in the convergence region (independent Hurwitz evaluation).
for s0 in [mp.mpf('1.5'),mp.mpf('2.5')]:
    a=2*mp.zeta(2*s0-1)+mp.zeta(2*s0)
    b=2*mp.zeta(2*s0-1,2)-mp.zeta(2*s0,2)
    assert abs(a+b-(4*mp.zeta(2*s0-1)-1))<mp.mpf('1e-60')
# Full scalar Weyl slope at fixed mu (zeta scaling and zero-mode measure).
def scalar_W(R, mu):
    return Wz-Z0*mp.log(mu*R)-mp.log(mu*R)-mp.log(4*mp.pi)/2
assert abs((scalar_W(2,mp.mpf('.7'))-scalar_W(1,mp.mpf('.7')))/mp.log(2)+mp.mpf(1)/3)<mp.mpf('1e-60')
# Classical AdS3 action: compare bulk/GH/area terms with the exact total,
# evaluate the logarithmic counterterm, and check additive scheme dependence.
ell=mp.mpf('1.7')
G=mp.mpf('.008')
c=3*ell/(2*G)
mu=mp.mpf('.7')
adsrows=[]
for R in [mp.mpf('.5'),mp.mpf(1),mp.mpf(2),mp.mpf(4)]:
    for eps in [mp.mpf('1e-2'),mp.mpf('1e-4'),mp.mpf('1e-6'),mp.mpf('1e-8')]:
        rho=mp.log(2*R/eps)
        bulk=ell/(4*G)*(mp.sinh(2*rho)-2*rho)
        gh=-ell/(2*G)*mp.sinh(2*rho)
        area=ell/(2*G)*mp.sinh(rho)**2
        total=ell/(4*G)*(mp.exp(-2*rho)-1-2*rho)
        assert abs(bulk+gh+area-total)<mp.mpf('1e-42')
        logct=-c/3*mp.log(mu*eps)
        const=-ell/(4*G)-c/3*mp.log(2)
        residual=total+logct+c/3*mp.log(mu*R)-const
        expected=ell/(4*G)*(eps/(2*R))**2
        assert abs(residual-expected)<mp.mpf('1e-58')
        # Lorentzian spatial circumference: cell and defining cutoff conventions.
        cap=2*mp.pi*ell*mp.sinh(rho)/(4*G)
        eps_cell=R/mp.sinh(rho)
        assert abs(cap-mp.pi*c/3*R/eps_cell)<mp.mpf('1e-48')
        assert abs(cap-mp.pi*c/3*(R/eps-eps/(4*R)))<mp.mpf('1e-48')
        adsrows.append([str(R),str(eps),str(c),str(total),str(logct),str(total+logct),str(residual),str(cap),str(eps_cell)])
with (DATA/'ads_anomaly_checks.csv').open('w',newline='') as f:
    cw=csv.writer(f);cw.writerow(['R','epsilon_FG','c_CFT','bulk_GH_area_total','log_counterterm','regulated_plus_counterterms','finite_epsilon_correction','spatial_capacity','epsilon_cell']);cw.writerows(adsrows)
# Closed electromagnetic FLRW comparison: checks of published formulas.
# Units here set l_P = 1. This is not a new WDW solution or cosmological fit.
lam_zeta = mp.zeta(-3) - mp.zeta(-1)
assert abs(lam_zeta - mp.mpf(11)/120) < mp.mpf('1e-60')
q_zeta = 1 - 2*lam_zeta
assert abs(q_zeta - mp.mpf(49)/60) < mp.mpf('1e-60')
# a^{-q}|psi|^2 da becomes a gamma density in x = 3*pi*a^2/2.
k = 3*mp.pi/2
rms_zeta = mp.sqrt(lam_zeta/k)
mean_zeta = mp.gamma(lam_zeta+mp.mpf('.5')) / mp.gamma(lam_zeta) / mp.sqrt(k)
# Evaluate second moment independently with the normalized gamma density.
second_moment = mp.quad(lambda x: x**lam_zeta * mp.exp(-x), [0,1,mp.inf]) / (k*mp.gamma(lam_zeta))
assert abs(second_moment-rms_zeta**2)<mp.mpf('1e-58')
for J in (1, 2, 10, 100):
    assert sum(j*(j*j-1) for j in range(1,J+1)) == J*(J-1)*(J+1)*(J+2)//4
S = mp.mpf('2.88e122') # reference entropy reported in arXiv:2210.02629v3
L_lambda = mp.sqrt(S/mp.pi)
lambda_eq32 = S/(2*mp.pi) # Eq. (32), using a0=L_lambda
assert abs(4*mp.pi*(lambda_eq32/L_lambda)**2/S-1)<mp.mpf('1e-60')
# The printed expressions do not give a single consistent lambda.
# These are audit-only values, including Eq. (35) with just the square restored.
prefactors = {
    'eq32_lambda': lambda_eq32,
    'eq35_missing_square_restored_lambda': S/mp.pi,
    'eq36_lambda': S/(4*mp.pi),
    'eq39_lambda': S/(3*mp.pi**2),
}
prefactor_scale_spread = (max(prefactors.values())/min(prefactors.values()))**mp.mpf('.25')
assert abs(prefactor_scale_spread-(3*mp.pi)**mp.mpf('.25'))<mp.mpf('1e-60')
reported_rms = L_lambda/(mp.sqrt(6)*mp.pi) # Eq. (45), not derived anew
reported_a_planck = mp.sqrt(2*L_lambda/(3*mp.pi)) # Eq. (49), in l_P units, not Eq. (51)
# HBMB alternate subtraction sign test. The seed belongs to section 3.2;
# unit response parameters are only a conditional comparison.
b_original = mp.mpf(2)/3
nu_example = mp.mpf(1)/5
b_alt = nu_example-mp.mpf(1)/3
alpha_alt = 1/(2*b_alt)
assert abs(b_alt+mp.mpf(2)/15)<mp.mpf('1e-60')
assert abs(alpha_alt+mp.mpf(15)/4)<mp.mpf('1e-60')
assert abs(1/(2*b_original)-mp.mpf(3)/4)<mp.mpf('1e-60')
flrw_checks = dict(lambda_zeta=str(lam_zeta), q_zeta=str(q_zeta),
    mean_a_zeta_lP=str(mean_zeta), rms_a_zeta_lP=str(rms_zeta),
    reported_entropy=str(S), j_max_from_eq32_leading=str((2*S/mp.pi)**mp.mpf('.25')),
    rms_reported_eq45_lP=str(reported_rms), a_planck_from_eq49_lP=str(reported_a_planck),
    preprint_prefactors={k:str(v) for k,v in prefactors.items()},
    fourth_root_prefactor_spread=str(prefactor_scale_spread),
    b_original=str(b_original), b_alt_at_nu_point2=str(b_alt),
    alpha_alt_at_unit_response=str(alpha_alt),
    notes="Algebraic checks of published formulas; the prefactor audit concerns the accessible arXiv version, not the verified journal equation sequence. No new WDW solution or fit.")
(DATA/'flrw_and_hbmb_checks.json').write_text(json.dumps(flrw_checks,indent=2))
# figure styles
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':11,'axes.labelsize':12,'axes.titlesize':12,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,'figure.dpi':160,'savefig.dpi':600,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',dpi=600)
    plt.close(fig)
# Fig 1: filters, on equal nominal eigenvalue cutoff
u=np.linspace(0,5,500)
fig,ax=plt.subplots(figsize=(6.3,3.55))
ax.plot(u,(u<=1).astype(float),lw=2.2,label='Sharp projector')
ax.plot(u,np.exp(-u),lw=2.2,label=r'Exponential weight $e^{-u}$')
ax.set(xlabel=r'Dimensionless eigenvalue $u=\lambda/X^2$',ylabel='Spectral weight',ylim=(-.035,1.08));ax.grid(alpha=.22);ax.legend(frameon=False)
save(fig,'spectral_filters')
# Fig 2: unsubtracted finite residuals illustrate distinct finite constants; error panel.
arr=np.array(rows)
fig,axs=plt.subplots(2,1,figsize=(6.5,5.5),sharex=True)
ax=axs[0]; ax.semilogx(arr[:,0],arr[:,2]-(2/3)*np.log(arr[:,0]),label='Sharp (power + log subtracted)',lw=2.0)
ax.semilogx(arr[:,0],arr[:,6],label='Proper time (power + log subtracted)',lw=2)
ax.semilogx(arr[:,0],arr[:,8],label='Damped log (leading term subtracted)',lw=2)
for v,col in [(float(C_sharp),'C0'),(float(C_heat),'C1'),(float(Wz),'C2')]:ax.axhline(v,color=col,ls=':',alpha=.85)
ax.set_ylabel('Finite residual');ax.legend(frameon=False,loc='best');ax.grid(alpha=.2)
ax=axs[1];sel=arr[:,0]<=1000
ax.loglog(arr[sel,0],abs(arr[sel,3]),'o',ms=3,label='Sharp exact residual')
ax.loglog(arr[sel,0],abs(arr[sel,4]),'--',label=r'Expansion through $L^{-4}$')
ax.loglog(arr[sel,0],abs(arr[sel,3]-arr[sel,4]),label='Absolute remainder',lw=1.6)
ax.set(xlabel=r'Cutoff index $L$ (or $X$ for smooth methods)',ylabel='Absolute error');ax.grid(alpha=.2,which='both');ax.legend(frameon=False)
fig.tight_layout();save(fig,'determinant_comparison')
summary=dict(zeta0=str(Z0),zeta_prime=str(Zprime),W_zeta=str(Wz),W_zeta_independent=str(Wz_ind),C_sharp=str(C_sharp),C_proper_time=str(C_heat),max_barnes_error=max(x[1] for x in checks),sample_rows=[r for r in rows if r[0] in [2,3,10000]],mass_slopes_at_512=[r for r in srows if r[1]==512],scheme_checks_passed=True,ads_checks_passed=True,zero_mode_and_T_identity_passed=True,flrw_and_hbmb_checks_passed=True,passed=True,notes="Mass deformation excludes the constant harmonic for all q. All numerical outputs are author-verification illustrations of analytical formulas, not novel physical data. No fitted cosmological parameters.")
(DATA/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
