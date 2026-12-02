function W=Build_2D_Fast_Transformation(Px,Py,Gx,Gy,K,Topology_X,Topology_Y)
% Построить  матрицу быстрого 2D-преобразования по массиву ядер
% Px,Py,Gx,Gy – массивы оснований разрядных переменных с родовыми именами i и %j по координатам X,Y.
% K - массив ядер по слоям К{m}{Zy,Zx}(uy,ux,vy,vx);
% W(Uy,Ux,Vy,Vx) - ортогональное 2D-преобразование. 
% Uy,Ux координаты входного поля,
% Vy,Vx - координаты спектральной области 
% © А.Ю.Дорогов
k=length(Px); % число слоев - порядок предфрактала
Nx=prod(Px);
Mx=prod(Gx);
Ny=prod(Py);
My=prod(Gy);
W=zeros(Ny,Nx,My,Mx); %Создание   четырехмерной матрицы преобразования
for Ux=1:Nx
    [ux{1:k}]=ind2sub(Px,Ux);
    for Uy=1:Ny
        [uy{1:k}]=ind2sub(Py,Uy);
        for Vx=1:Mx
            [vx{1:k}]=ind2sub(Gx,Vx);
            for Vy=1:My
                [vy{1:k}]=ind2sub(Gy,Vy);
                f=1;
                for m=1:k
                    [Zx,Uex(m),Vex(m)]=Get_Kernel_Receptor_Axon_Value(ux,vx,Px,Gx,m,Topology_X);
                    [Zy,Uey(m),Vey(m)]=Get_Kernel_Receptor_Axon_Value(uy,vy,Py,Gy,m,Topology_Y);
                    f=f*K{m}{Zy,Zx}(uy{m},ux{m},vy{m},vx{m});
                end
                W(Uey(1),Uex(1),Vey(k),Vex(k))=f;
            end
        end
    end
end
