import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- 核心物理计算类 (保留原始逻辑并优化) ---
class RigorousAFMPhotonicCrystal:
    def __init__(self):
        # 默认参数（将被Streamlit输入覆盖）
        self.H_a = 197.0
        self.H_e = 540.0
        self.M_s = 22.0     
        self.gamma_r = 1.0
        self.gamma_m = 0.001
        self.eps_A = 4.0
        self.eps_0_B = 10.0
        self.eps_inf_B = 2.0
        self.gamma_e = 0.005
        self.mu_B = 1.0
        self.num_periods = 9
        self.omega_T = 501.5 
        self.d_total_norm = 0.2 

    def _get_tensor_mu_A(self, omega_reduced, H_field):
        omega_0_real = self.gamma_r * np.sqrt(2 * self.H_e * self.H_a + self.H_a**2)
        omega_m_real = self.gamma_r * self.M_s
        omega_c_real = self.gamma_r * H_field
        
        w0 = omega_0_real / self.omega_T
        wm = omega_m_real / self.omega_T
        wc = omega_c_real / self.omega_T
        w = omega_reduced + 1j * self.gamma_m
        
        term1 = (w0 - wc) / ((w0 - wc)**2 - w**2)
        term2 = (w0 + wc) / ((w0 + wc)**2 - w**2)
        mu_1 = 1.0 + wm * (term1 + term2)
        
        term3 = 1.0 / ((w0 - wc)**2 - w**2)
        term4 = 1.0 / ((w0 + wc)**2 - w**2)
        mu_2 = wm * omega_reduced * (term3 - term4)
        return mu_1, mu_2

    def _get_eps_B(self, omega_reduced):
        return self.eps_inf_B + (self.eps_0_B - self.eps_inf_B) / (1.0 - omega_reduced**2 - 1j * self.gamma_e * omega_reduced)

    def calc_tmm(self, omega_reduced, thickness_ratio, theta_deg, H_field):
        theta = np.radians(theta_deg)
        d_A = self.d_total_norm * (thickness_ratio / (1.0 + thickness_ratio))
        d_B = self.d_total_norm * (1.0 / (1.0 + thickness_ratio))
        
        k0 = omega_reduced 
        kx = k0 * np.sin(theta)

        # A层
        mu_1, mu_2 = self._get_tensor_mu_A(omega_reduced, H_field)
        mu_eff = mu_1 - (mu_2**2 / mu_1)
        kz_A = np.sqrt(self.eps_A * mu_eff * k0**2 - kx**2 + 0j)
        q_A = kz_A / (k0 * mu_eff)
        delta_A = 1j * mu_2 * kx / (mu_1 * mu_eff * k0) 
        
        M11_A = np.cos(kz_A * d_A) + 1j * (delta_A / q_A) * np.sin(kz_A * d_A)
        M12_A = -1j / q_A * np.sin(kz_A * d_A)
        M21_A = -1j * ((q_A**2 - delta_A**2) / q_A) * np.sin(kz_A * d_A)
        M22_A = np.cos(kz_A * d_A) - 1j * (delta_A / q_A) * np.sin(kz_A * d_A)
        M_A = np.array([[M11_A, M12_A], [M21_A, M22_A]])

        # B层
        eps_B = self._get_eps_B(omega_reduced)
        kz_B = np.sqrt(eps_B * self.mu_B * k0**2 - kx**2 + 0j)
        q_B = kz_B / (k0 * self.mu_B)
        
        M11_B = np.cos(kz_B * d_B)
        M12_B = -1j / q_B * np.sin(kz_B * d_B)
        M21_B = -1j * q_B * np.sin(kz_B * d_B)
        M22_B = np.cos(kz_B * d_B)
        M_B = np.array([[M11_B, M12_B], [M21_B, M22_B]])

        M_period = np.dot(M_A, M_B)
        M_total = np.linalg.matrix_power(M_period, self.num_periods)
        
        q_in, q_out = np.cos(theta), np.cos(theta)
        m11, m12, m21, m22 = M_total[0,0], M_total[0,1], M_total[1,0], M_total[1,1]
        
        r = (q_in * m11 + q_in * q_out * m12 - m21 - q_out * m22) / (q_in * m11 + q_in * q_out * m12 + m21 + q_out * m22)
        return np.abs(r)**2

# --- Streamlit 页面交互逻辑 ---
st.set_page_config(page_title="AFM光子晶体寻优工具", layout="wide")
st.title("反铁磁光子晶体反射率分析与寻优工具")
st.markdown("基于转移矩阵法 (TMM) 的严格推导版")

# 初始化计算类
sim = RigorousAFMPhotonicCrystal()

# --- 侧边栏：底层物理参数 ---
st.sidebar.header("🛡️ 1. 底层物理参数")
sim.H_a = st.sidebar.number_input("H_a (各向异性场)", value=197.0)
sim.H_e = st.sidebar.number_input("H_e (交换场)", value=540.0)
sim.M_s = st.sidebar.number_input("M_s (磁化因子)", value=22.0)
sim.gamma_r = st.sidebar.number_input("gamma_r (旋磁比)", value=1.0)
sim.gamma_m = st.sidebar.number_input("gamma_m (磁阻尼)", value=0.001, format="%.4f")
sim.eps_A = st.sidebar.number_input("eps_A (反铁磁介电)", value=4.0)
sim.eps_0_B = st.sidebar.number_input("eps_0_B (低频介电)", value=10.0)
sim.eps_inf_B = st.sidebar.number_input("eps_inf_B (高频介电)", value=2.0)
sim.gamma_e = st.sidebar.number_input("gamma_e (介电阻尼)", value=0.005, format="%.3f")
sim.num_periods = st.sidebar.number_input("N (周期数)", value=9, step=1)
sim.omega_T = st.sidebar.number_input("omega_T (基准频率)", value=501.5)
sim.d_total_norm = st.sidebar.slider("d_norm (约化总厚度)", 0.05, 1.0, 0.2)

# --- 主界面分区 ---
tab1, tab2 = st.tabs(["📈 1D 单参数扫描", "🎯 3D 多参数寻优"])

# --- TAB 1: 1D 扫描 ---
with tab1:
    st.header("反射率光谱扫描 (1D)")
    col1, col2, col3 = st.columns(3)
    with col1: base_ratio = st.number_input("厚度比基准 (d_A/d_B)", value=4.0)
    with col2: base_theta = st.number_input("入射角基准 (度)", value=60.0)
    with col3: base_H = st.number_input("外磁场基准 (kG)", value=1.0)
    
    fixed_conditions = {'ratio': base_ratio, 'theta': base_theta, 'H_field': base_H}
    
    c1, c2 = st.columns([1, 2])
    with c1:
        var_choice = st.radio("选择扫描对比变量", ["入射角度 (theta)", "厚度比 (ratio)", "外磁场 (H_field)"])
        var_map = {"入射角度 (theta)": "theta", "厚度比 (ratio)": "ratio", "外磁场 (H_field)": "H_field"}
        var_name = var_map[var_choice]
    with c2:
        if var_name == "theta": vals_str = st.text_input("输入对比角度 (逗号隔开)", "0.0, 30.0, 60.0")
        elif var_name == "ratio": vals_str = st.text_input("输入对比厚度比 (逗号隔开)", "1.0, 4.0, 8.0")
        else: vals_str = st.text_input("输入对比磁场值 (逗号隔开)", "0.0, 1.0, 5.0")
        var_values = [float(x.strip()) for x in vals_str.split(",")]
        
    f_min, f_max = st.slider("约化频率扫描范围 (ω/ω_T)", 0.5, 1.5, (0.9, 1.1))
    
    if st.button("开始 1D 计算"):
        with st.spinner('正在进行 5000 级高分辨率采样...'):
            freqs = np.linspace(f_min, f_max, 5000)
            fig1 = plt.figure(figsize=(10, 5))
            for idx, v in enumerate(var_values):
                r = v if var_name == 'ratio' else fixed_conditions['ratio']
                t = v if var_name == 'theta' else fixed_conditions['theta']
                h = v if var_name == 'H_field' else fixed_conditions['H_field']
                R_list = [sim.calc_tmm(w, r, t, h) for w in freqs]
                plt.plot(freqs, R_list, label=f'{var_name}={v}', linewidth=1.5)
            
            plt.title(f"Reflectance Spectra - Tuning {var_name}")
            plt.xlabel("Reduced Frequency (ω/ω_T)")
            plt.ylabel("Reflectance (R)")
            plt.grid(True, alpha=0.3, linestyle=':')
            plt.legend()
            st.pyplot(fig1)

# --- TAB 2: 3D 寻优 ---
with tab2:
    st.header("多参数耦合寻优 (3D)")
    st.info("系统将遍历参数空间，寻找指定频率下的最大反射率点。")
    
    col_a, col_b, col_c = st.columns(3)
    with col_a: fixed_freq = st.number_input("固定约化频率 (ω/ω_T)", value=1.025, format="%.4f")
    with col_b: r_threshold = st.slider("云图显示阈值 (R > x)", 0.0, 1.0, 0.4)
    with col_c: grid_res = st.select_slider("扫描精度", options=[10, 16, 20, 24], value=16)

    if st.button("执行 3D 空间寻优"):
        with st.spinner('正在搜索最佳耦合点...'):
            H_vals = np.linspace(0.0, 5.0, grid_res)
            Ratio_vals = np.linspace(0.1, 8.0, grid_res)
            Theta_vals = np.linspace(0.0, 89.0, grid_res)
            
            pts = []
            best_p = {'H': 0, 'ratio': 0, 'theta': 0, 'R': -1}
            
            for h in H_vals:
                for r in Ratio_vals:
                    for t in Theta_vals:
                        R = sim.calc_tmm(fixed_freq, r, t, h)
                        if R > best_p['R']:
                            best_p = {'H': h, 'ratio': r, 'theta': t, 'R': R}
                        if R > r_threshold:
                            pts.append([t, h, r, R])
            
            # 显示寻优结果卡片
            st.success(f"### 🎯 最佳寻优结果 (R = {best_p['R']*100:.2f}%)")
            res_c1, res_c2, res_c3 = st.columns(3)
            res_c1.metric("外加磁场 (H_field)", f"{best_p['H']:.2f} kG")
            res_c2.metric("厚度比 (d_A/d_B)", f"{best_p['ratio']:.2f}")
            res_c3.metric("入射角度 (Theta)", f"{best_p['theta']:.2f}°")
            
            if pts:
                pts = np.array(pts)
                fig2 = plt.figure(figsize=(10, 7))
                ax = fig2.add_subplot(111, projection='3d')
                sc = ax.scatter(pts[:,0], pts[:,1], pts[:,2], c=pts[:,3], cmap='jet', alpha=0.6, s=30)
                plt.colorbar(sc, label='Reflectance', shrink=0.6)
                ax.set_xlabel('Theta (deg)')
                ax.set_ylabel('H_field')
                ax.set_zlabel('Ratio')
                st.pyplot(fig2)
            else:
                st.warning("在此范围内未找到超过阈值的反射点。")

st.markdown("---")
st.caption("注：图像生成采用 matplotlib 渲染，计算过程可能视机器性能耗时 1-5 秒。")
