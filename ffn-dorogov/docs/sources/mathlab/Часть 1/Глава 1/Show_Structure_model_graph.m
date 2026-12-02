function Show_Structure_model_graph(R)
%показать граф структурной модели
% R - набор слабозаполненых межслойных ранговых матриц
% © А.Ю.Дорогов
K=get_number_of_nodes_in_Kernel_Layers(R); % Определение числа вершин по слоям
Rf=get_full_rank_matrix(R,K);
show_graph(Rf,K); % построить граф структурной модели
% --------------------------------------------------------------------
		function K=get_number_of_nodes_in_Kernel_Layers(R)
% Определение числа вершин по слоям в ядерной нейронной сети
% R - массив слабозаполненных ранговых матриц
L=length(R);
for m=1:L
	[K(m),K(m+1)]=size(R{m});
end
% --------------------------------------------------------------------
function Rf=get_full_rank_matrix(R,K)
%Построить полную ранговую матрицу сети в виде слабозаполненной матрицы Rf
% Rf=sparse(Kf,Kf); %Образование полной ранговой матрицы
% Kf=sum(K); % полное число вершин в структурной моделе
% R - набор межслойных ранговых матриц
% K - число вершин по слоям
% © А.Ю.Дорогов
Layers=length(K); % число слоев
Sfi=[1];
Sfj=[1];
Sfr=[1];
Offset_i=0;
Offset_j=K(1);
for m=1:Layers-1          
    [Si,Sj,Sr]=find(R{m});
    dim=size(Si);
    if dim(1)==1
        Si=Si';
        Sj=Sj';
        Sr=Sr';
    end
    Sfi=cat(1,Sfi,Si+Offset_i);
    Sfj=cat(1,Sfj,Sj+Offset_j);
    Sfr=cat(1,Sfr,Sr);
    Offset_i=Offset_i+K(m);
    Offset_j=Offset_j+K(m+1);
end
S=[Sfi, Sfj, Sfr];
Rf=spconvert(S);
% --------------------------------------------------------------------
function show_graph(Rf,K)
% отобразить граф структурной модели
% Rf - полная ранговая матрица
% K- распределение числа вершин по слоям
% © А.Ю.Дорогов
Layers=length(K); % число слоев
XY=[];
str={};
Mx=max(K);
for m=1:Layers
    X=ones(K(m),1)*m;
    for d=1:K(m)
        Y(d,1)=-K(m)/2+d;
        str=[str; {int2str(d-1)}];
    end
    XY=[XY;[X,Y]];
    clear Y;
end
gplot(Rf,XY);
text(XY(:,1),XY(:,2),str,'BackgroundColor',[.7 .9 .7],'EdgeColor','b','FontSize',14,...
	'Margin',5, 'LineWidth',3); %показать вершины
axis off;