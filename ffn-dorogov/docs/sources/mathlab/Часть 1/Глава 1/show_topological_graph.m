function show_topological_graph(T)
% отобразить  топологический граф
%Т - набор топологических матриц
% © А.Ю.Дорогов
DX=50; dy=10; x1=dy;
axis ij; axis off; hold on;
n=length(T); %число слоев
for r=1:n
    [U(r,1),V(r,1)]=size(T{r});
	T{r}; %отобразить топологические матрицы в рабочем окне
end
D=max(max([U V])); %максимальный размер топологической матрицы
N=U(1,1);
Yt{1}=Y_coordinate(D,N,dy);% Y-координаты вершин 
Xt{1}=x1*ones(N,1); % X-координаты вершин 
for r=1:n
    [N,M]=size(T{r});
    Y1=Y_coordinate(D,N,dy); % Y-координаты вершин рецепторов
    Y2=Y_coordinate(D,M,dy); % Y-координаты вершин аксонов
    x2=x1+DX;
    X=[x1;x2];
    [Row,Col]=find(T{r}); %ненулевые значения топологической матрицы
    K=length(Row);
    for m=1:K
        Y=[Y1(Row(m));Y2(Col(m))];
        line(X,Y);
    end
    Xt=horzcat(Xt,{x2*ones(M,1)}); %накопление X-координат по слоям
    Yt=horzcat(Yt,{Y2}); %накопление Y-координат по слоям
    x1=x2;
end
VP=[U(1);V];
for r=1:n+1
    str={};
    for k=1:VP(r)
      str=[str, {int2str(k-1)}]; %формирование  текстового номера вершины
	end
	if r==1
		text(Xt{r},Yt{r},str,'BackgroundColor','y'); %показать входные вершины
	else
		text(Xt{r},Yt{r},str,'BackgroundColor',[.7 .9 .7],'EdgeColor','red'); %показать вершины
	end
end