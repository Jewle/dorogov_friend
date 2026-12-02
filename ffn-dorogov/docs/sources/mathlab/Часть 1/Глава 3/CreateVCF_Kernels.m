function K=CreateVCF_Kernels(P)
%Создать ядра ВКФ-преобразования
% P - массив оснований разрядных переменных 
% K - массив ядер по слоям К{m}{Z}{u,v)
L=length(P);% Число слоев
for m=1:L
    Km=Get_KernelAmount(P,P,m); %число ядер в слое
    p=P(m); %размерность ядер в слое
    for Z=1:Km
        W=VCF_kernel(p); %матрица ядра
        K{m}{Z}=W;
    end
end
%--------------------------------------------------------------------
            function W=VCF_kernel(p)
%Генератор ядер для ВКФ-преобразования
for u=0:p-1
    for v=0:p-1
        W(u+1,v+1)=exp(-j*2*pi/p*(u*v));
    end
end
W=1/sqrt(p)*W;
