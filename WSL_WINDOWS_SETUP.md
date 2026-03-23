# WSL/Windows 环境配置指南

## 问题诊断

你在WSL中遇到了以下错误：
```
\\wsl.localhost\Ubuntu\home\chen1hao133\pygame 2.6.1 (SDL 2.28.4, Python 3..txt
```

这个问题表明：
1. 你在Windows环境中运行了代码（不是WSL）
2. 使用的是PyGame 2.6.1（Windows版本）
3. 遇到了字体加载的TypeError

## 解决方案

### 方案1：在WSL中运行（推荐）

```bash
# 在WSL终端中运行
cd /home/chen1hao133
python3 snake_game.py
```

确保已安装依赖：
```bash
pip install -r requirements.txt
```

### 方案2：在Windows中运行（需要修复）

如果要在Windows中运行：

1. **安装正确的PyGame版本**：
```bash
pip install pygame==2.5.2
```

2. **使用修复后的代码**：
我们已经修复了`snake_game.py`中的字体加载问题。

### 方案3：统一环境

#### 选项A：完全使用WSL
```bash
# 在WSL中安装所有依赖
cd /home/chen1hao133
pip install --break-system-packages -r requirements.txt
python3 snake_game.py
```

#### 选项B：完全使用Windows
1. 在Windows PowerShell中克隆仓库
2. 安装Python 3.8+和pip
3. 安装依赖：`pip install -r requirements.txt`
4. 运行：`python snake_game.py`

## 常见问题解决

### 1. PyGame字体错误
**症状**：`TypeError: expected str, bytes or os.PathLike object, not int`

**修复**：代码已更新，使用安全的字体加载方式`_get_font()`函数。

### 2. WSL显示问题
**症状**：窗口不显示或立即关闭

**解决**：
```bash
# 确保DISPLAY设置正确
export DISPLAY=:0

# 在Windows中安装X11服务器（如VcXsrv或Xming）
# 然后配置WSL使用该服务器
```

### 3. 依赖版本冲突
**症状**：不同环境中的PyGame版本不一致

**解决**：
```bash
# 统一版本为2.5.2
pip uninstall pygame
pip install pygame==2.5.2
```

## 验证环境

运行测试脚本：
```bash
python3 test_imports.py
python3 debug_pygame.py
```

## 文件说明

- `snake_game.py` - 已修复字体加载问题
- `requirements.txt` - 指定PyGame 2.5.2版本
- `run.sh` - 便捷运行脚本
- `debug_pygame.py` - 环境诊断工具

## 快速开始

```bash
# 在WSL中
chmod +x run.sh
./run.sh install     # 安装依赖
./run.sh test        # 测试游戏
./run.sh train-fast  # 快速训练AI
```

## 如果问题仍然存在

1. 检查Python版本：`python3 --version`
2. 检查PyGame版本：`python3 -c "import pygame; print(pygame.version.ver)"`
3. 运行诊断：`python3 debug_pygame.py`
4. 查看完整错误信息：运行程序时不要重定向输出

## 联系支持

如果以上方法都无法解决问题，请提供：
1. 完整的错误信息
2. 运行环境（WSL/Windows版本）
3. Python和PyGame版本
4. 运行的具体命令