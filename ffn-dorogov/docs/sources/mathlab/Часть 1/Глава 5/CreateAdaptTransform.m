function K=CreateAdaptTransform(X,Y,P,G,s,Filter,Topology)
%построить адаптивное преобразование
% X - входные вектора-строки обучающего множества
% Y - выходные вектора-строки обучающего множества
% s - размер обучающего множества
% P,G - размерности ядер
% Topology - указатель на функцию выбора топологии
% MultFactorX,MultFactorY множители фрактального произведения 
% K{m}{z}(u,v) - массив ядер, m -номер слоя, z- номер ядра, (u,v)-индексы
% элементов ядра 
% © А.Ю.Дорогов
[MultFactorX,MultFactorY]=DecompositionSet(X,Y,P,G,Filter);
k=length(P); %число слоев
for m=1:k % номер слоя
    L=Get_KernelAmount(P,G,m);  % число ядер в слое
    p=P(m);
    um=1; vm=1;
    for Z=1:L %номер ядра в слое
            [u,v,Um,Vm,iU,iV]= invTopology(P,G,m,Z,um,vm,Topology);
            Xms=[]; Yms=[]; %матрицы входных и выходных векторов обучающего множества
            u{m}=':'; v{m}=':';
            for e=1:p
                x=[]; y=[];
                FactorX=MultFactorX{e};
                FactorY=MultFactorY{e};
                FactorXm=FactorX{m};
                FactorYm=FactorY{m};
                Xm=FactorXm(u{m:end});
                Ym=FactorYm(v{1:m});
                x(1,:)=Xm;
                y(1,:)=Ym;
                Xms=vertcat(Xms,x); %формирование матрицы входных векторов компоненты
                Yms=vertcat(Yms,y); %формирование матрицы выходных векторов компоненты
            end
            W=FindKernel(Xms,Yms); %Построение ядра 
            K{m}{Z}=W;
    end
end
% --------------------------------------------------------------------
  function W=FindKernel(X,Y)
 %найти наиболее подходящее ядро при несовместной системе
 % X,Y - мультипликативные компоненты векторов обучающего множества
  rX=rank(X);
  rXY=rank([X,Y]);
  while rX<rXY % решение несовместно
      X=X(1:end-1,:); %уменьшение объема обучающего множества
      Y=Y(1:end-1,:); %уменьшение объема обучающего множества
      rX=rank(X);
      rXY=rank([X,Y]);
  end
  W=X\Y;
