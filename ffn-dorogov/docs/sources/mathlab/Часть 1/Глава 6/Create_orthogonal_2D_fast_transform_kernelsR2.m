function K=Create_orthogonal_2D_fast_transform_kernelsR2(S,Px,Py,Filter,Topology_X,Topology_Y)
%функция строит набор 2D-ядер быстрого  ортогонального преобразования приспособленного к изображению  S c повторением ядер
% S - изображение двумерная функция
% Px,Py - матрицы оснований системы счисления для строк и столбцов матрицы S
% Filter - указатель на функцию фрактального фильтра
% %Topology_X,Topology_Y - указатели на функции топологий преобразования 
% K - массив ядер по слоям К{m}{Zy,Zx}(uy,ux,vy,vx);
% © А.Ю.Дорогов
k=length(Px); %число слоев быстрого  преобразования
N=prod(Py); %число строк матрицы S
M=prod(Px); %число столбцов матрицы S
Qy=InPermutation(Py,Py,Topology_Y); %построить перестановку для терминального рецепторного поля
S=S(Qy,:); %перестановка строк
Qx=InPermutation(Px,Px,Topology_X); %построить перестановку для терминального рецепторного поля
S=S(:,Qx); %перестановка столбцов
s=1; %масштабный уровень фильтра
Finp=S;
Pxn=Px;
Pyn=Py;
for m=1:k
        [Factor,Fout,Pxn,Pyn]=Get_Censor_2D_Factor(Pxn,Pyn,Filter,Finp,s);
        %Factor - поблочно -нормированный фактор множитель, размерность
        %совпадает с Finp
        % Fout - фильтрованная матрица с редуцированной размерностью
        Lx=Get_KernelAmount(Px,Px,m);  % число ядер в слое по координате X
        Ly=Get_KernelAmount(Py,Py,m);  % число ядер в слое по координате Y
        um=1; vm=1;
        for Zx=1:Lx
            [ux,vx,Um,Vm]= invTopology(Px,Px,m,Zx,um,vm,Topology_X);
            x=SUB2ind(Pxn,ux(m+1:k)); %номер блока по координате X
            for Zy=1:Ly
                [uy,vy,Um,Vm]= invTopology(Py,Py,m,Zy,um,vm,Topology_Y);
                y=SUB2ind(Pyn,uy(m+1:k)); %номер блока по координате Y
                f2D=Select_Block(Factor,x,y,Px(m),Py(m)); %выделение блока из матрицы
                W3D=Create_2D_orthogonal_adapted_kernelR(f2D); %построить трехмерное ядро
                K{m}{Zy,Zx}=W3D; %набор ядер 2D-преобразования
            end
        end
        Finp=Fout;
end
