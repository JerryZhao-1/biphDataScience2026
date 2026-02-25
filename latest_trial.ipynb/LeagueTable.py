import pandas as pd
import numpy as np
import os

def generate_league_table(data_path):
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 1. Game-level aggregation (直接提取 went_ot)
    print("Aggregating shift-level data to Game-level...")
    game_level = df.groupby('game_id').agg(
        home_team=('home_team', 'first'),
        away_team=('away_team', 'first'),
        went_ot=('went_ot', 'first'),      # ✅ 直接从原数据获取加时赛标记！
        home_goals=('home_goals', 'sum'),
        away_goals=('away_goals', 'sum')
    ).reset_index()
    
    # 判断主队是否获胜
    game_level['home_win'] = game_level['home_goals'] > game_level['away_goals']
    
    # 2. Reshape Data for Team-Level Evaluation
    print("Reshaping Home and Away records...")
    
    # 主队视角记录
    home_records = game_level[['game_id', 'home_team', 'home_goals', 'away_goals', 'went_ot', 'home_win']].copy()
    home_records.columns = ['game_id', 'team', 'GF', 'GA', 'is_ot', 'is_win']
    
    # 客队视角记录
    away_records = game_level[['game_id', 'away_team', 'away_goals', 'home_goals', 'went_ot', 'home_win']].copy()
    away_records['is_win'] = ~away_records['home_win'] # 客队胜负与主队相反
    away_records.drop(columns=['home_win'], inplace=True)
    away_records.columns = ['game_id', 'team', 'GF', 'GA', 'is_ot', 'is_win']
    
    # 将主客场记录堆叠在一起 (现在 records 长度应该是 1312 * 2 = 2624 行)
    records = pd.concat([home_records, away_records], ignore_index=True)
    
    # ✅ 核心逻辑：精准计算 W (胜), L (常规时间负), OTL (加时赛负)
    records['W'] = records['is_win'].astype(int)
    records['L'] = ((~records['is_win']) & (~records['is_ot'])).astype(int)
    records['OTL'] = ((~records['is_win']) & (records['is_ot'])).astype(int)
    
    # 3. Calculate Team-Level Aggregation (赛季汇总)
    print("Computing season totals for all 32 teams...")
    league_table = records.groupby('team').agg(
        GP=('game_id', 'count'),
        W=('W', 'sum'),
        L=('L', 'sum'),
        OTL=('OTL', 'sum'),
        GF=('GF', 'sum'),
        GA=('GA', 'sum')
    ).reset_index()
    
    # 计算积分 (胜=2分，加时负=1分) 和净胜球
    league_table['PTS'] = league_table['W'] * 2 + league_table['OTL'] * 1
    league_table['GD'] = league_table['GF'] - league_table['GA']
    
    # 4. Sorting rules: 排序逻辑 (PTS -> W -> GD)
    print("Sorting league table...")
    league_table = league_table.sort_values(
        by=['PTS', 'W', 'GD'], 
        ascending=[False, False, False]
    ).reset_index(drop=True)
    
    # 格式化 Rank
    league_table.index = league_table.index + 1
    league_table.reset_index(inplace=True)
    league_table.rename(columns={'index': 'Rank'}, inplace=True)
    
    # 整理列的顺序，符合传统体育积分榜规范
    league_table = league_table[['Rank', 'team', 'GP', 'W', 'L', 'OTL', 'PTS', 'GF', 'GA', 'GD']]
    
    return league_table

if __name__ == "__main__":
    # 配置你的路径
    base_dir = r"d:\A\Warton"
    data_path = os.path.join(base_dir, "Data", "whl_2025.csv")
    out_csv = os.path.join(base_dir, "Data", "LeagueTable.csv")
    
    # 运行并生成
    table = generate_league_table(data_path)
    table.to_csv(out_csv, index=False)
    
    print("\n" + "="*50)
    print("🏆 FINAL WHL LEAGUE TABLE (Top 10) 🏆")
    print("="*50)
    print(table.head(10).to_string(index=False))