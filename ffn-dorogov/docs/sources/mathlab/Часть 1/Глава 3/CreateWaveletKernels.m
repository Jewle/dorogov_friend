function K=CreateWaveletKernels(P,G,F,Topology)
% Создать ядра быстрого Вейвлет преобразованаия
% P,G – массивы оснований разрядных переменных с родовыми именами i и j.
% K - массив ядер по слоям К{m}{Z}{u,v)
% Topology - указатель на функцию топологии
% F{} - набор ячеек содержащих матрицы образующий импульсов по поликадам 
% © А.Ю.Дорогов
N=prod(P); %Размерность прееобразования
L=length(P);% Число слоев
for m=1:L
    Km=Get_KernelAmount(P,G,m);
    p=P(m);
    g=G(m);
    for Z=1:Km %предварительное заполнение ядер
        K{m}{Z}=eye(p,g); %p*g матрица единичная матрица
    end
end
[v{1:L}]=deal(1); %позиции ядер образующих импульсов
for m=1:L
    for U=1:N
        [u{1:L}]=ind2sub(P,U);
        [Z,Um,Vm]=Get_Kernel_Receptor_Axon_Value(u,v,P,G,m,Topology);
        K{m}{Z}=F{L-m+1}; 
    end
end

