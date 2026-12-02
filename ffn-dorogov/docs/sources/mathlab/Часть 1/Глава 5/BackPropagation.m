function [K,delta]=BackPropagation(Topology,K,P,G,Xz,Zx,YM,gamma)
%Обратное распространение ошибки вычисление градиента, коррекция коэффициентов 
%P,G - основания разрядных переменных
% K - массив ячеек K{m}{Z}(um,vm) с ядрами
% Xz - входной вектор примера
% Zx - целевой вектор примера
% YM{m} - вектора по слоям
% Topology - указатель на функцию топологии преобразования
% gamma - коэффициент обучаемости
% © А.Ю.Дорогов
n=length(K); %число слоев преобразования 
delta=YM{n}-Zx;
X{1}=Xz;
X(2:n)=YM(1:n-1); %входные вектора по слоям
for m=n:-1:1
    Wm=K{m}; %ядра слоя
    L=length(Wm); %число ядер в слое
    delta2=zeros(1,L*P(m)); %предопределение вектора обобщенных ошибок
    Xm=X{m}; %входной вектор в слое m
    for Z=1:L
        W=Wm{Z}; %матрица ядра
        [Pm,Gm]=size(W); % размерности ядра
        Gradient=zeros(Pm,Gm); %предопределение матриц градиента ядра
        s=zeros(1,Pm);
        for um=1:Pm
            s(um)=0;
            for vm=1:Gm
                [u,v,Um,Vm]=invTopology(P,G,m,Z,um,vm,Topology);
                s(um)=s(um)+delta(Vm)*W(um,vm);
                Gradient(um,vm)=Xm(Um)*delta(Vm); %вычисление матрицы градиента
            end
            delta2(Um)=s(um); %обобщенная ошибка предшествующего слоя
        end
        Wnew=W-gamma*tanh(Gradient); %коррекция матрицы ядра
        K{m}{Z}=Wnew; %замена ядра
    end
    delta=delta2;
end
