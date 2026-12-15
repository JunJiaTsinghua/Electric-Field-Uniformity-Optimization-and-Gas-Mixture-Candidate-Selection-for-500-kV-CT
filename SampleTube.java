import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
public class SampleTube {
 static Path folder=Paths.get("three").toAbsolutePath();
 static void test(String id,double r,double gap,double hm,double lm,boolean tube,double step)throws Exception{
  String label=id+(tube?"_lead":"_plain")+"_"+step;
  if(!Files.exists(folder.resolve(label+".csv"))||Files.exists(folder.resolve("profiles/"+label+".csv")))return;
  Model m=ModelUtil.loadCopy("Read",folder.resolve(label+".mph").toString());
  double z=500*hm,lo=z-lm/2,hi=z+lm/2;
  ArrayList<double[]> list=new ArrayList<double[]>();
  for(int j=0;j<2;j++){
   for(int i=0;i<901;i++)list.add(new double[]{(j==0?1:-1)*(r+1),.2,25+.5*i,j});
   for(int i=0;i<401;i++)list.add(new double[]{(j==0?1:-1)*154,.2,25+(z-25)*i/400.,j+2});
   for(int i=0;i<241;i++)list.add(new double[]{(j==0?1:-1)*(165-11*Math.cos(Math.PI*i/240)),.2,z+11*Math.sin(Math.PI*i/240),j+4});
   for(int i=0;i<241;i++)list.add(new double[]{(j==0?1:-1)*(122-3*Math.cos(Math.PI*i/240)),.2,hi-2+3*Math.sin(Math.PI*i/240),j+6});
   for(int i=0;i<241;i++)list.add(new double[]{(j==0?1:-1)*(122-3*Math.cos(Math.PI*i/240)),.2,lo+2-3*Math.sin(Math.PI*i/240),j+8});
  }
  double[][] p=new double[3][list.size()];for(int i=0;i<list.size();i++)for(int j=0;j<3;j++)p[j][i]=list.get(i)[j];
  m.result().numerical().create("pr","Interp");m.result().numerical("pr").set("data","dset1");m.result().numerical("pr").selection().geom("g",3);m.result().numerical("pr").selection().all();
  m.result().numerical("pr").set("expr",new String[]{"es.normE/(1[kV/mm])","V/(1[kV])","x/(1[mm])","y/(1[mm])","z/(1[mm])"});m.result().numerical("pr").set("unit","1");m.result().numerical("pr").set("recover","off");m.result().numerical("pr").set("ext",0);m.result().numerical("pr").set("coorderr","off");m.result().numerical("pr").setInterpolationCoordinates(p);
  double[][][] values=m.result().numerical("pr").getData();
  try(PrintWriter w=new PrintWriter(Files.newBufferedWriter(folder.resolve("profiles/"+label+".csv")))){
   w.println("line,x_mm,y_mm,z_mm,E_kV_mm,V_kV");
   for(int i=0;i<list.size();i++){
    for(int j=0;j<3;j++)if(Math.abs(values[2+j][0][i]-p[j][i])>1e-5)throw new IllegalStateException("coord");
    w.println((int)list.get(i)[3]+","+p[0][i]+","+p[1][i]+","+p[2][i]+","+values[0][0][i]+","+values[1][0][i]);
   }
  }
  ModelUtil.remove("Read");
 }
 public static void main(String[] args)throws Exception{
  Files.createDirectories(folder.resolve("profiles"));
  test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,false,2.4);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,true,2.4);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,false,2.4);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,true,2.4);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,false,1.6);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,true,1.6);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,false,1.6);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,true,1.6);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,false,1.2);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,true,1.2);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,false,1.2);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,true,1.2);
 }
}
