import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 物理核心计算类 (保持严谨推导逻辑不变)
# ==========================================
class RigorousAFMPhotonicCrystal:
    def __init__(self):
        # 内部变量将在执行时由 Streamlit UI 组件覆盖
        self.H_a = 197.0
        self.H_e = 533.0
        self.M_s = 7.04     
        self.gamma_r = 1.0
        self.gamma_m = 0.00005
        self.eps_A = 5.5
        
        self.eps_0_B = 30.4
        self.eps_inf_B = 5.34
        self.gamma_e = 0.008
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

        tiny = 1e-15
        denom1 = ((w0 - wc)**2 - w**2)
        denom2 = ((w0 + wc)**2 - w**2)
        if abs(denom1) < tiny: denom1 += tiny
        if abs(denom2) < tiny: denom2 += tiny

        term1 = (w0 - wc) / denom1
        term2 = (w0 + wc) / denom2
        mu_1 = 1.0 + wm * (term1 + term2)

        term3 = 1.0 / denom1
        term4 = 1.0 / denom2
        mu_2 = wm * omega_reduced * (term3 - term4)

        if abs(mu_1) < tiny:
            mu_1 = mu_1 + tiny
        
        return mu_1, mu_2

    def _get_eps_B(self, omega_reduced):
        tiny = 1e-15
        den = (1.0 - omega_reduced**2 - 1j * self.gamma_e * omega_reduced)
        if abs(den) < tiny: den += tiny
        return self.eps_inf_B + (self.eps_0_B - self.eps_inf_B) / den

    def calc_tmm(self, omega_reduced, thickness_ratio, theta_deg, H_field):
        theta = np.radians(theta_deg)
        tiny = 1e-15

        d_A = self.d_total_norm * (thickness_ratio / (1.0 + thickness_ratio))
        d_B = self.d_total_norm * (1.0 / (1.0 + thickness_ratio))
        
        k0 = omega_reduced 
        if abs(k0) < tiny: return 0.0
        kx = k0 * np.sin(theta)

        # ====== 反铁磁层 A ======
        mu_1, mu_2 = self._get_tensor_mu_A(omega_reduced, H_field)
        mu_eff = mu_1 - (mu_2**2 / mu_1)
        if abs(mu_eff) < tiny: mu_eff += tiny
        
        kz_A = np.sqrt(self.eps_A * mu_eff * k0**2 - kx**2 + 0j)
        denom_qA = (k0 * mu_eff)
        if abs(denom_qA) < tiny: denom_qA += tiny
        q_A = kz_A / denom_qA
        if abs(q_A) < tiny: q_A = tiny + 1j*tiny 

        denom_delta = (mu_1 * mu_eff * k0)
        if abs(denom_delta) < tiny: denom_delta += tiny
        delta_A = 1j * mu_2 * kx / denom_delta 
        
        M11_A = np.cos(kz_A * d_A) + 1j * (delta_A / q_A) * np.sin(kz_A * d_A)
        M12_A = -1j / q_A * np.sin(kz_A * d_A)
        M21_A = -1j * ((q_A**2 - delta_A**2) / q_A) * np.sin(kz_A * d_A)
        M22_A = np.cos(kz_A * d_A) - 1j * (delta_A / q_A) * np.sin(kz_A * d_A)
        M_A = np.array([[M11_A, M12_A], [M21_A, M22_A]])

        # ====== 离子晶体层 B ======
        eps_B = self._get_eps_B(omega_reduced)
        kz_B = np.sqrt(eps_B * self.mu_B * k0**2 - kx**2 + 0j)
        denom_qB = (k0 * self.mu_B)
        if abs(denom_qB) < tiny: denom_qB += tiny
        q_B = kz_B / denom_qB
        if abs(q_B) < tiny: q_B = tiny + 1j*tiny 
        
        M11_B = np.cos(kz_B * d_B)
        M12_B = -1j / q_B * np.sin(kz_B * d_B)
        M21_B = -1j * q_B * np.sin(kz_B * d_B)
        M22_B = np.cos(kz_B * d_B)
        M_B = np.array([[M11_B, M12_B], [M21_B, M22_B]])

        # ====== 级联与边界匹配 ======
        M_period = np.dot(M_A, M_B)
        M_total = np.linalg.matrix_power(M_period, self.num_periods)
        
        q_in = np.cos(theta)
        q_out = np.cos(theta)
        
        m11, m12 = M_total[0,0], M_total[0,1]
        m21, m22 = M_total[1,0], M_total[1,1]
        
        r = (q_in * m11 + q_in * q_out * m12 - m21 - q_out * m22) / (q_in * m11 + q_in * q_out * m12 + m21 + q_out * m22)
        return np.abs(r)**2

    def generate_1d_fig(self, freq_range, var_name, var_values, fixed_params):
        """生成并返回1D图像对象，不再直接savefig"""
        fig, ax = plt.subplots(figsize=(10, 6))
        styles = ['-', '--', '-.']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for idx, val in enumerate(var_values):
            ratio = val if var_name == 'ratio' else fixed_params['ratio']
            theta = val if var_name == 'theta' else fixed_params['theta']
            H_field = val if var_name == 'H_field' else fixed_params['H_field']
            
            R_list = [self.calc_tmm(w, ratio, theta, H_field) for w in freq_range]
            ax.plot(freq_range, R_list, color=colors[idx%3], linestyle=styles[idx%3], 
                     linewidth=1.8, alpha=0.9, label=f'{var_name} = {val}')

        ax.set_title(f'Smooth Reflectance Spectra\nTuning: {var_name}', fontsize=14)
        ax.set_xlabel('Reduced Frequency ($\\omega / \\omega_T$)', fontsize=12)
        ax.set_ylabel('Reflectance (R)', fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=11)
        fig.tight_layout()
        return fig

    def generate_3d_fig(self, fixed_freq, H_range, ratio_range, theta_range):
        """生成并返回3D耦合图像对象及最佳点，附带智能寻谷警告"""
        warning_msg = None
        # 预扫描寻找真实的谐振低谷
        test_w = np.linspace(0.98, 1.05, 1000)
        test_R = [self.calc_tmm(w, 1.0, 45.0, 3.0) for w in test_w]
        actual_best_freq = test_w[np.argmin(test_R)]
        
        if np.min(test_R) > 0.99 and abs(fixed_freq - 1.025) < 0.01:
             warning_msg = f"输入频率 {fixed_freq} 处于全反射死区。程序已自动在附近找到真实谐振谷底并对齐至 {actual_best_freq:.5f} 进行多参数计算。"
             fixed_freq = actual_best_freq

        H_pts, ratio_pts, theta_pts, R_pts = [], [], [], []
        best_point = {'H': 0, 'ratio': 0, 'theta': 0, 'R': float('inf')}
        
        for h in np.linspace(H_range[0], H_range[-1], 20):
            for r in np.linspace(ratio_range[0], ratio_range[-1], 20):
                for t in np.linspace(theta_range[0], theta_range[-1], 20):
                    R = self.calc_tmm(fixed_freq, r, t, h)
                    
                    if R < best_point['R']:
                        best_point = {'H': h, 'ratio': r, 'theta': t, 'R': R}

                    if R < 0.95: 
                        H_pts.append(h)
                        ratio_pts.append(r)
                        theta_pts.append(t)
                        R_pts.append(R)

        if not R_pts:
             return None, None, "当前频段下未发生任何共振隧穿（均为100%全反射），无法成图！请调整物理参数。"

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(theta_pts, H_pts, ratio_pts, c=R_pts, cmap='viridis_r', s=40, alpha=0.8) 
        cbar = fig.colorbar(sc, ax=ax, pad=0.1, shrink=0.7)
        cbar.set_label('Reflectance (R < 0.95)')

        ax.set_title(f'Unified Multi-Parameter Coupling at $\\omega/\\omega_T$ = {fixed_freq:.5f}', fontsize=14)
        ax.set_xlabel('Incident Angle (theta)')
        ax.set_ylabel('H_field')
        ax.set_zlabel('Thickness Ratio (d_A/d_B)')
        fig.tight_layout()
        
        return fig, best_point, warning_msg

# ==========================================
# Streamlit 前端界面逻辑
# ==========================================
st.set_page_config(page_title="一维反铁磁光子晶体反射率分析", layout="wide")
st.title("一维反铁磁光子晶体反射率分析工具")

# 侧边栏：全局物理参数输入
st.sidebar.header("⚙️ 底层物理与材料参数")
with st.sidebar.form("physics_params_form"):
    H_a = st.number_input("1. 反铁磁各向异性场 H_a", value=197.0)
    H_e = st.number_input("2. 反铁磁交换场 H_e", value=533.0)
    M_s = st.number_input("3. 反铁磁子格磁化因子 M_s", value=7.04)
    gamma_r = st.number_input("4. 旋磁比 gamma_r", value=1.0)
    gamma_m = st.number_input("5. 反铁磁磁阻尼系数 gamma_m", value=0.00005, format="%.5f")
    eps_A = st.number_input("6. 反铁磁介电常数 eps_A", value=5.5)
    eps_0_B = st.number_input("7. 离子晶体低频介电常数 eps_0_B", value=30.4)
    eps_inf_B = st.number_input("8. 离子晶体高频介电常数 eps_inf_B", value=5.34)
    gamma_e = st.number_input("9. 离子晶体介电阻尼系数 gamma_e", value=0.008, format="%.3f")
    num_periods = st.number_input("10. 晶体周期数 N", value=9, step=1)
    omega_T = st.number_input("11. 离子晶体基准频率 omega_T", value=501.5)
    d_total_norm = st.number_input("12. 体系约化光学总厚度 d_norm", value=0.2)
    st.form_submit_button("确认物理参数")

# 主界面：实验条件设置
st.header("🔬 实验环境与扫描设置")

col1, col2 = st.columns(2)
with col1:
    st.subheader("基准实验状态")
    base_ratio = st.number_input("厚度比 d_A/d_B 基准值", value=0.8)
    base_theta = st.number_input("入射光角度(度) 基准值", value=45.0)
    base_H = st.number_input("外加磁场 H_field 基准值", value=3.0)

with col2:
    st.subheader("模块分析设置")
    scan_choice = st.selectbox("单参数扫描变量", options=["1. 厚度比 (ratio)", "2. 入射角度 (theta)", "3. 外加磁场 (H_field)"], index=1)
    
    c1, c2 = st.columns(2)
    f_min = c1.number_input("扫描频率下限", value=0.90, format="%.3f")
    f_max = c2.number_input("扫描频率上限", value=1.10, format="%.3f")
    
    fixed_freq = st.number_input("多参数耦合 目标考量频率 (约化值)", value=0.995, format="%.4f")

# 解析用户的选择项，以便分配特征值
choice_map = {"1. 厚度比 (ratio)": 'ratio', "2. 入射角度 (theta)": 'theta', "3. 外加磁场 (H_field)": 'H_field'}
var_name = choice_map[scan_choice]

if var_name == 'ratio':
    var_values = [0.5, 1.0, 2.0]
elif var_name == 'H_field':
    var_values = [1.0, 3.0, 5.0]
else:
    var_values = [0.0, 45.0, 60.0]

# ==========================================
# 触发计算与结果展示
# ==========================================
st.divider()
if st.button("🚀 开始运行仿真分析", type="primary"):
    # 实例化并赋予页面上的物理参数
    sim = RigorousAFMPhotonicCrystal()
    sim.H_a, sim.H_e, sim.M_s = H_a, H_e, M_s
    sim.gamma_r, sim.gamma_m = gamma_r, gamma_m
    sim.eps_A, sim.eps_0_B, sim.eps_inf_B = eps_A, eps_0_B, eps_inf_B
    sim.gamma_e, sim.num_periods = gamma_e, num_periods
    sim.omega_T, sim.d_total_norm = omega_T, d_total_norm

    fixed_conditions = {'ratio': base_ratio, 'theta': base_theta, 'H_field': base_H}
    freq_range = np.linspace(f_min, f_max, 5000)

    st.subheader("📊 单参数调控扫描结果")
    with st.spinner('正在计算超高分辨率的一维反射率光谱图，请稍候...'):
        fig1 = sim.generate_1d_fig(freq_range, var_name, var_values, fixed_conditions)
        st.pyplot(fig1)

    st.divider()

    st.subheader("🌐 三维多参数耦合寻优结果")
    with st.spinner('正在全维度扫描三维耦合面，并搜寻最佳透射隧穿点...'):
        fig2, best_point, warning_msg = sim.generate_3d_fig(
            fixed_freq=fixed_freq,
            H_range=[0.0, 5.0],
            ratio_range=[0.1, 8.0],
            theta_range=[0.0, 89.0]
        )
        
        if warning_msg:
            st.warning(warning_msg)
            
        if fig2 is None:
            st.error("❌ " + warning_msg)
        else:
            # 布局优化：左侧放图，右侧放最佳点数据
            col_img, col_data = st.columns([2, 1])
            with col_img:
                st.pyplot(fig2)
            with col_data:
                st.success("✅ **三维多参数寻优成功**")
                st.markdown("### 🎯 最佳耦合条件 (最低反射率点)")
                st.metric(label="透射通道对应反射率 (R)", value=f"{best_point['R']*100:.2f} %")
                st.markdown(f"""
                - **外加磁场 ($H$):** `{best_point['H']:.2f}` kG
                - **膜厚度比 ($d_A/d_B$):** `{best_point['ratio']:.2f}`
                - **入射角度 ($\\theta$):** `{best_point['theta']:.2f}` 度
                """)
