function K=CreateAdaptOrthogonalTransform(X,Y,P,G,Filter,Topology)
%Построить адаптивное трансформирующее ортогональное преобразование
% X - входной вектор-строка обучающего множества
% Y - выходной вектор-строка обучающего множества
% P,G - размерности ядер
% Topology - указатель на функцию выбора топологии
% MultFactorX,MultFactorY множители фрактального произведения 
% K{m}{z}(u,v) - массив ядер, m -номер слоя, z- номер ядра, (u,v)-индексы
% элементов ядра 
% © А.Ю.Дорогов
Q=InPermutation(P,G,Topology); %построить перестановку для терминального рецепторного поля
X=X(:,Q); %перестановка столбцов
Q=OutPermutation(P,G,Topology); %построить перестановку для терминального рецепторного поля
Y=Y(:,Q); %перестановка столбцов
[MultFactorX,MultFactorY]=DecompositionSet2(X,Y,P,G,Filter);
k=length(P); %число слоев
for m=1:k % номер слоя
    L=Get_KernelAmount(P,G,m);  % число ядер в слое
    um=1; vm=1;
    for Z=1:L %номер ядра в слое
            [u,v,Um,Vm,iU,iV]= invTopology(P,G,m,Z,um,vm,Topology);
            u{m}=':'; v{m}=':';
            FactorX=MultFactorX{1};
            FactorY=MultFactorY{1};
            FactorXm=FactorX{m};
            FactorYm=FactorY{m};
            x=FactorXm(u{m:end});
            y=FactorYm(v{1:m});
            W=FindOrthogonalKernel(x,y); %Построение ядра  
            K{m}{Z}=W;
    end
end
