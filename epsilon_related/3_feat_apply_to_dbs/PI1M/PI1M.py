import os
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
from joblib import Parallel, delayed

def _single_mol_calc(smiles, calculator, len_desc):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol:
            return calculator.CalcDescriptors(mol)
    except:
        pass
    return [np.nan] * len_desc

def apply_descriptor_pipeline_lsf(input_file, output_file, rule_file):
    print(f"⏳ 集群任务开始处理: {input_file}")
    
    df = pd.read_csv(input_file)
    smiles_list = df.iloc[:, 0].tolist()
    performance_col = df.iloc[:, 1]

    descriptor_names = [desc[0] for desc in Descriptors._descList]
    descriptor_calculator = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)
    len_desc = len(descriptor_names)

    # 🚀 LSF 核心优化：动态获取集群通过 bsub -n 参数分配给你的真实核心数
    # 如果找不到（比如本地测试），则默认使用 4 核
    lsf_cores = os.environ.get('LSB_DJOB_NUMPROC')
    n_cores = int(lsf_cores) if lsf_cores else 4
    print(f"📊 LSF 环境检测成功。分配核心数: {n_cores}，正在启动并行计算...")

    # 集群上推荐使用 loky 后端，兼容性和鲁棒性最强
    descriptor_values = Parallel(n_jobs=n_cores, backend="loky")(
        delayed(_single_mol_calc)(smi, descriptor_calculator, len_desc) for smi in smiles_list
    )

    new_desc_df = pd.DataFrame(descriptor_values, columns=descriptor_names).fillna(0)

    with open(rule_file, 'r', encoding='utf-8') as f:
        saved_features = json.load(f)

    aligned_features_df = new_desc_df[saved_features].copy()
    
    final_data = pd.DataFrame()
    final_data['smiles'] = smiles_list
    
    cleaned_perf = performance_col.replace(r'^\s*$', np.nan, regex=True).dropna()
    if not cleaned_perf.empty:
        final_data['Performance'] = performance_col

    final_data = pd.concat([final_data, aligned_features_df], axis=1)
    final_data.to_csv(output_file, index=False)
    print(f"🎉 集群高通量处理完成！输出维度: {final_data.shape}")

if __name__ == '__main__':
    # 注意：在服务器上运行时，请确保这些绝对路径在服务器环境中也存在，或者改为服务器上的相对路径
    apply_descriptor_pipeline_lsf(
        input_file='./PI1M_v2.csv',
        output_file='./PI1M_descriptors_lsf.csv',
        rule_file='./descriptor_selected_features.json'
    )