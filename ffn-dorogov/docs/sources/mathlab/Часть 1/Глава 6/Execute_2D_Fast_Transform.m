function S=Execute_2D_Fast_Transform(K,F,Py,Px,Gy,Gx,Topology_X,Topology_Y)
%Выполнить быстрое 2D-преобразование заданное массивом ядер K над  2D -функцией F
% K - массив ядер по слоям К{m}{Zy,Zx}(uy,ux,vy,vx);
% F(Uy,Ux) - входная 2D-функция
% Topology_X, Topology_Y указатели на функции топологий по координатам X и Y
% S(Vy,Vx) - выходной 2D-спектр
% Vy,Vx - координаты спектральной области 
% Py,Px - размерности входного пространственного поля
% Gy,Gx - размерности выходного спектрального поля
% © А.Ю.Дорогов
n=length(K); %число слоев преобразования 
S1=F;
for m=1:n
    Wm=K{m}; %ядра слоя
    [Ly,Lx]=size(Wm); %число ядер в слое
    S2=zeros(size(S1)); %предопределение только для ортогональных преобразований
    for Zx=1:Lx
        for Zy=1:Ly
            W=Wm{Zy,Zx};
            [Pym,Pxm,Gym,Gxm]=size(W); % размерности ядра
            for vxm=1:Gxm
                for vym=1:Gym
                    s=0;
                    for uxm=1:Pxm
                       [ux,vx,Umx,Vmx]= invTopology(Px,Gx,m,Zx,uxm,vxm,Topology_X);
                        for uym=1:Pym
                            [uy,vy,Umy,Vmy]= invTopology(Py,Gy,m,Zy,uym,vym,Topology_Y);
                            s=s+S1(Umy,Umx)*W(uym,uxm,vym,vxm);
                        end
                    end
                    S2(Vmy,Vmx)=s;
                end
            end
        end
    end
    S1=S2;
end
S=S2;
