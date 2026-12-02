function K=CreateFourierKernels(P,Topology)
%Создать ядра быстрого преобразования фурье
% P – массив оснований разрядных переменных 
% K - массив ядер по слоям К{m}{Z}(u,v)
% Topology - указатель на функцию топологии
L=length(P);
N=prod(P); % размерность преобразование
for U=1:N
    [u{1:L}]=ind2sub(P,U);
    for V=1:N
        [v{1:L}]=ind2sub(P,V);
         for m=1:L
            [Z,Um,Vm]=Get_Kernel_Receptor_Axon_Value(u,v,P,P,m,Topology);
            Jm=SUB2IND(P(1:m-1),v(1:m-1))-1; % параметр ядра
            exp_arg=-2*pi*j*((u{m}-1)*(v{m}-1)/P(m)+(u{m}-1)*Jm/prod(P(1:m)));
            Wuv=1/sqrt(P(L-m+1))*exp(exp_arg);
            K{m}{Z}(u{m},v{m})=Wuv;
        end
    end
end
%--------------------------------------------------------------------
            function Jm=SUB2IND(P,v)
%Расширение МАТЛАБ функции sub2ind
L=length(P);
if L>=2
    Jm=sub2ind(P,v{1:L});
elseif L==1
    Jm=v{1};
elseif L==0
    Jm=1;
end
%--------------------------------------------------------------------
            function F=CreateFourierBasis(P)
%Создать фурье базис в естественном упорядочении
% P – массив оснований разрядных переменных
% F(U,V) - комплекснозначная матрица базиса Фурье
N=prod(P); % размерность преобразования
A=1/sqrt(N);
for U=1:N
    for V=1:N
        arg=-j*2*pi/N*(U-1)*(V-1);
        F(U,V)=A*exp(arg);
    end
end

