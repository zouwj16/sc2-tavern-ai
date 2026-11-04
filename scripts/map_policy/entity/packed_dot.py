"""Exact Q12 dot products with paired reads from packed weight storage."""


def source(weight_count):
    return '''void N4DotParts (int offset, int count, int bias) {
    int i=0;int end;int sum;int w;int x;int product;int address;int packed;
    int whole=bias;int remainder=0;
    if(N4CompiledDot(offset,count,bias)) { return; }
    if(offset<0 || count<0 || offset>WEIGHT_COUNT-count) { N4Fail("weight bounds");return; }
    while(i<count) {
        if(n4_inputMaximum<=65535) {
            end=MinI(count,i+n4_chunk);sum=0;
            // Align once, then decode two exact weights from each int32.
            if((offset+i)%2!=0 && i<end) {
                packed=n4_weights[(offset+i)/8192][((offset+i)/2)%4096];
                sum+=(((packed>>16)&65535)-32768)*n4_input[i];i+=1;
            }
            while(i+1<end) {
                address=offset+i;
                packed=n4_weights[address/8192][(address/2)%4096];
                sum+=((packed&65535)-32768)*n4_input[i];
                sum+=(((packed>>16)&65535)-32768)*n4_input[i+1];i+=2;
            }
            if(i<end) {
                packed=n4_weights[(offset+i)/8192][((offset+i)/2)%4096];
                sum+=((packed&65535)-32768)*n4_input[i];i+=1;
            }
            whole+=sum/4096;remainder+=sum%4096;
        } else {
            w=N4WeightRaw(offset+i);x=n4_input[i];product=w*(x%4096);
            whole+=w*(x/4096)+product/4096;remainder+=product%4096;i+=1;
        }
    }
    n4_dotWhole=whole;n4_dotRemainder=remainder;
}'''.replace('WEIGHT_COUNT',str(weight_count))
