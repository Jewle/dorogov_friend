function [Sf,Z,E]=Get_Free_Degrees(R,Layers)
%Рассчитать степени свободы и вычислительную эффективность слабосвязанной
%нейронной сети с нормальными модулями
%R - массив ячеек, каждая содержит ранговую матрицу межслойного перехода
% ранговая матрица может быть представлена в форме full или sparse
%Layers - массив ячеек, каждая содержит веса ядер слоя  нейронной сети
% Sf - число степеней свободы
% Z - число вычислительных операций
% E - выигрыш по числу операций умножения
% © А.Ю.Дорогов
K=length(Layers); %число слоев нейронной сети
fP=Layers(1).fP; %размерности рецепторных полей
Vertex(1).s=fP; %модальные переменные в первом слое
Z=0;
for m=1:K
    fP=Layers(m).fP;
    fG=Layers(m).fG; %размерности аксоновых полей
    fR=min([fP,fG],[],2); %ранги модулей
    Vertex(m).r=fR; %ранги модулей
    Z=Z+sum(fP.*fG); %число операций умножения
end
N=sum(Layers(1).fP(:)); %размерность входного поля нейронной сети
M=sum(Layers(end).fG(:)); %размерность выходного поля нейронной сети
E=(N*M)/Z; % выигрыш по числу операций умножения
%Прямой проход алгоритма расчета
for m=1:K-1
    c=min([Vertex(m).s,Vertex(m).r],[],2);
    Vertex(m).c=c;
    Rm=R{m};
    [N,M]=size(Rm);
    for j=1:M
        s(j,1)=sum(min([c,Rm(:,j)],[],2));
    end
    Vertex(m+1).s=s;
end
%Обратный проход алгоритма расчета
fG=Layers(K).fG;
Vertex(K).c_=fG;
for m=K:-1:2
    s_=min([Vertex(m).c_,Vertex(m).r],[],2);
    Vertex(m).s_=s_;
    Rm=R{m-1};
    [N,M]=size(Rm);
    for i=1:N
        c_(i,1)=sum(min([s_,Rm(i,:)'],[],2));
    end
    Vertex(m-1).c_=c_;
end
%Влияние вершин
SA=0;
for m=1:K
    SA=SA+sum((Vertex(m).s).*(Vertex(m).c_));
end
%Влияние связей 
Trd=0;
for m=1:K-1
    Rm=R{m};
    [N,M]=size(Rm);
    for i=1:N
        for j=1:M
            dT=min(Vertex(m).c(i),Rm(i,j))*min(Vertex(m+1).s_(j),Rm(i,j));
            Trd=Trd+dT;
        end
    end
end
Sf=SA-Trd; %число степеней свободы
