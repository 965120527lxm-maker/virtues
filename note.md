## Python Project
how to under stand a python project?
1. to import functions or classes from other files
2. the life process of common projects. (also , the life process of the objects is something important to understand the whole picture) 

### import rules

#### 我们推荐的import方法只有一种: 从根目录出发写引用路径. 

第一个例子, 对于根目录里的文件
```
model/
    utils.py
main.py
```
其中
```py
#utils
print("this is utils 的顶层代码")
def tools():
    print("in tools")
if __name__=="__main__":   
    print("this is the test of utils module")
```
直接导入就好了.
```py
#main
import model.utils as u

if __name__=="__main__": 
    u.tools()   
``` 
注意, 这里会产生的结果是, 

```
this is utils 的顶层代码
in tools
```

这是因为, main从utils import一个module的时候就会运行顶层代码. 而if __name__...下的则不会被运行. 即使我们单独使用 `from utils import tools`, utils的顶层代码也还是会运行. 

那么, 为什么 if __name__ ... 下的不会被运行呢? 这是因为, __name__ 的含义是, 
....


第二个例子, 需要子目录文件互相引用的时候:
```
main.py
config/
    __init__.py
    utils.py
service/
    __init__.py
    db.py
    login.py
```
在service.db需要应用config/utils 的tools时, 
```py
#service/db.py
from config.utils import tools
```
注意, s 依赖utils, 但是如果此时utils 还依赖s的话, 就会有循环依赖的问题, 报错会是: `Import Initialized Modules`.

这样的写法, 根目录的main是可以准确无误地运行的.

如果我们需要单独检查db.py的实现情况,在根目录使用 `python -m service.db`.

或者, 在脚本顶部手动将根目录加入sys.path. 不过这种做法在大型项目中会导致路径的混乱, 不推荐使用.  

```py
import sys
from pathlib import Path

# 自动定位到 my_project/ 根目录
ROOT_DIR=Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))
```


#### 还有一些其他的情况, 会使用相对路径的办法

有些项目会使用相对路径导入, 用来避免写死路径.
```py
#login.py
from .db import 
from ..config.utils import tools
```

相对路径会导致文件不能够直接运行, 因为"ImportError: attempted relative import with no known parent package"

但是, 避免了写死路径名称.

### from .py to .pyc to machine code.

.pyc will be stored in `__pycache__`. however , only those in modules will be stored.

.py -[compiler]-> Python bytecode (.pyc) -[CPython 虚拟机解释执行]-> 操作系统和CPU 执行底层操作. 

为什么要生成pyc, 然后再由虚拟机执行呢? 这是出于跨机器可执行的考虑(可移植性). 同时, python 运行时才能确定很多事情, 例如变量绑定的类型(因为python是动态类型语言. 注意, 强弱类型看的是隐式类型转换, 静态动态看的是在编译还是运行时确定类型). 如果要生成高效的机器码, 编译器往往要猜测这些情况. 

字节码+运行时可以实现动态的行为. 虚拟机可以在执行时 处理对象, 类型, 异常, 内存等细节.

更多关于此事的细节, 参考 *CPython Internals: Your Guide to the Python 3 Interpreter*.

### Common projects in python




## Alignment
配准一般有两种方式. 一种是人工方法, 一种是cv方法.

刚性配准可以拆分成这么几个原子操作: 平移, 旋转, 缩放. 非刚性配准则还包括一些细微的图像调整. 进行配准就是确定这些操作各自的参数. 

人工方法配准应该会由软件来记录参数. 

cv方法在寻找参数的时候应该会有一个目标函数, 例如最小化两张图片之间的强度差异, 或者让两者的组织结构最为相似. 

cv方法的一般操作流程包括:
1. 选定参考图和待配准图.
2. 预处理图像.
3. 寻找对应信息(matched features). 可以使用特征点方法, 也可以使用图像强度方法. 
4. 估计变换参数. 先尝试刚性和仿射变换, 如果组织形变明显, 可能需要非刚性变换. 错误匹配需要使用RANSAC方法排除.
5. 变换并重采样.
6. 检查配准质量.

以本项目官方给出的imagealignment.csv为例.  

```cs
0.0030273239131817036,1.2896024024947854,-11895.632666864709
-1.2896024024947854,0.0030273239131817036,28913.600558020305
0,0,1
```
这个csv代表一个3*3的仿射变换矩阵. 
对于图像变换, 我们一般有刚性变换, 仿射变换, 非刚性变换等. 刚性变换是一种特殊的仿射变换. 对于2-dim的仿射变换, 通常可以表示为:

$$
\begin{pmatrix}
x_1 \\
y_1 \\
1
\end{pmatrix}
=
\begin{pmatrix}
a & b & \beta_1 \\
c & d & \beta_2 \\
0 & 0 & 1 
\end{pmatrix}
@
\begin{pmatrix}
x_2 \\
y_2  \\
1 
\end{pmatrix}

$$

而非刚性变换则一般表示为:
令 x=[x_1,x_2], y=[y_1,y_2]
$$
T(x)=
\begin{bmatrix}
x_1+u_1(x_1,x_2) \\
x_2+u_2(x_1,x_2)
\end{bmatrix}
$$
如果采用离散图像坐标:
$$
T=
\begin{bmatrix}
u_1(i,j)\\
u_2(i,j)
\end{bmatrix}
, 
I_{warped}(y)=I_{moving}(T^{-1}(y))
$$


通常, 会通过以下能量函数来估计位移:
$$
min_u Similarity(I_{fixed}, I_{moving} \circ T)+ \lambda R(u)
$$

为了回顾image alignment的基础知识, 我们introduce 一本书. 

### Richard Szeliski，《Computer Vision: Algorithms and Applications》

本书主要介绍了cv的基础框架, 从图像的形成原理出发, 介绍图像数据的一般存储格式, 包含的信息, preprocessing的方法, 以及基于deep learning的recognition等后续的应用. 我们这次阅读的重点主要在第二章 image processing 以及第八章 image alignment and stitching. 

### alignment 的程序实现. 
详情见 xe 的内容.

## implement virtues on xenium
virtues: 
xenium+dapi+he + 空蛋配准
-
切割成tile
-
对齐之后输入encoder
-
遮挡进行decoder重建


